use crate::domain::{AGENT_MARK, EMPTY_MARK, OPPONENT_MARK};
use rand::prelude::*;
use serde::{Deserialize, Serialize};
use std::{
    collections::HashMap,
    fs::File,
    io::{self, Read, Write},
    path::Path,
};

#[derive(Serialize, Deserialize)]
pub struct QLearningAgent {
    pub board_size: usize,
    alpha: f64,
    gamma: f64,
    #[serde(with = "serde_qmap")]
    q_map: HashMap<Vec<i8>, Vec<f64>>,
}

impl QLearningAgent {
    pub fn new(board_size: usize, alpha: f64, gamma: f64) -> Self {
        Self {
            board_size,
            alpha,
            gamma,
            q_map: HashMap::new(),
        }
    }

    pub fn select_action(
        &mut self,
        state: &[i8],
        moves: &[usize],
        epsilon: f64,
        rng: &mut ThreadRng,
    ) -> usize {
        if moves.len() == 1 {
            return moves[0];
        }

        let row = self
            .q_map
            .entry(state.to_vec())
            .or_insert_with(|| vec![0.0; state.len()]);

        if rng.gen_range(0.0..1.0) < epsilon {
            return moves[rng.gen_range(0..moves.len())];
        }

        let mut best_value = f64::NEG_INFINITY;
        let mut chosen = moves[0];
        let mut ties = 0;

        for &mv in moves {
            let q = row[mv];
            if q > best_value + f64::EPSILON {
                best_value = q;
                chosen = mv;
                ties = 1;
            } else if (q - best_value).abs() < f64::EPSILON {
                ties += 1;
                if rng.gen_range(0..ties) == 0 {
                    chosen = mv;
                }
            }
        }

        chosen
    }

    pub fn update(
        &mut self,
        state: &[i8],
        action: usize,
        reward: f64,
        next_state: Option<&[i8]>,
        next_moves: &[usize],
        learn: bool,
    ) {
        if !learn {
            return;
        }

        let target = reward
            + self.gamma
                * next_state
                    .map(|ns| self.max_value(ns, next_moves))
                    .unwrap_or(0.0);

        let row = self
            .q_map
            .entry(state.to_vec())
            .or_insert_with(|| vec![0.0; state.len()]);
        let entry = &mut row[action];
        *entry += self.alpha * (target - *entry);
    }

    pub fn save<P: AsRef<Path>>(&self, path: P) -> io::Result<()> {
        self.save_with_progress(path, |_| {})
    }

    pub fn save_with_progress<P, F>(&self, path: P, mut progress: F) -> io::Result<()>
    where
        P: AsRef<Path>,
        F: FnMut(f64),
    {
        let mut writer = ProgressWriter::new(
            File::create(path)?,
            self.estimated_size_bytes(),
            &mut progress,
        );
        serde_json::to_writer_pretty(&mut writer, self).map_err(io::Error::other)?;
        writer.finish()
    }

    pub fn load<P: AsRef<Path>>(path: P) -> io::Result<Self> {
        let mut file = File::open(path)?;
        let mut buffer = String::new();
        file.read_to_string(&mut buffer)?;
        if buffer.trim().is_empty() {
            return Err(io::Error::new(
                io::ErrorKind::InvalidData,
                "model file is empty",
            ));
        }

        match serde_json::from_str::<Self>(&buffer) {
            Ok(agent) => Ok(agent),
            Err(_) => {
                #[derive(Deserialize)]
                struct LegacyDense {
                    board_size: Option<usize>,
                    alpha: f64,
                    gamma: f64,
                    q_values: Vec<f64>,
                }

                let legacy: LegacyDense =
                    serde_json::from_str(&buffer).map_err(io::Error::other)?;
                let size = legacy.board_size.unwrap_or(3);
                let mut agent = Self::new(size, legacy.alpha, legacy.gamma);

                let board_len = size * size;
                for (idx, value) in legacy.q_values.into_iter().enumerate() {
                    let state_index = idx / board_len;
                    let action = idx % board_len;
                    let mut state = vec![EMPTY_MARK; board_len];
                    decode_base3(state_index, board_len, &mut state);
                    let row = agent
                        .q_map
                        .entry(state)
                        .or_insert_with(|| vec![0.0; board_len]);
                    row[action] = value;
                }
                Ok(agent)
            }
        }
    }

    fn max_value(&self, state: &[i8], moves: &[usize]) -> f64 {
        if let Some(row) = self.q_map.get(state) {
            moves
                .iter()
                .map(|&mv| row[mv])
                .fold(None, |best: Option<f64>, val| match best {
                    Some(current) if current > val => Some(current),
                    _ => Some(val),
                })
                .unwrap_or(0.0)
        } else {
            0.0
        }
    }
}

impl QLearningAgent {
    fn estimated_size_bytes(&self) -> usize {
        self.q_map
            .iter()
            .map(|(state, values)| state.len() + values.len() * std::mem::size_of::<f64>())
            .sum()
    }
}

struct ProgressWriter<'a, W, F>
where
    W: Write,
    F: FnMut(f64),
{
    inner: W,
    total: usize,
    written: usize,
    last_report: usize,
    callback: &'a mut F,
}

impl<'a, W, F> ProgressWriter<'a, W, F>
where
    W: Write,
    F: FnMut(f64),
{
    fn new(inner: W, total: usize, callback: &'a mut F) -> Self {
        if total == 0 {
            callback(100.0);
        } else {
            callback(0.0);
        }
        Self {
            inner,
            total,
            written: 0,
            last_report: 0,
            callback,
        }
    }

    fn finish(mut self) -> io::Result<()> {
        (self.callback)(100.0);
        self.inner.flush()
    }
}

impl<W, F> Write for ProgressWriter<'_, W, F>
where
    W: Write,
    F: FnMut(f64),
{
    fn write(&mut self, buf: &[u8]) -> io::Result<usize> {
        let written = self.inner.write(buf)?;
        self.written += written;

        if self.total > 0 {
            let progress = (self.written as f64 / self.total as f64).min(1.0) * 100.0;
            let threshold = (self.total / 100).max(1);
            if self.written - self.last_report >= threshold || progress >= 100.0 {
                (self.callback)(progress);
                self.last_report = self.written;
            }
        }

        Ok(written)
    }

    fn flush(&mut self) -> io::Result<()> {
        self.inner.flush()
    }
}

fn decode_base3(mut value: usize, digits: usize, buffer: &mut [i8]) {
    assert!(digits <= buffer.len(), "buffer too small for decoded state");
    for idx in 0..digits {
        let cell_index = digits - idx - 1;
        buffer[cell_index] = match value % 3 {
            0 => EMPTY_MARK,
            1 => AGENT_MARK,
            _ => OPPONENT_MARK,
        };
        value /= 3;
    }
}

mod serde_qmap {
    use super::*;
    use serde::{Deserialize, Deserializer, Serializer, de::Error};

    pub fn serialize<S>(map: &HashMap<Vec<i8>, Vec<f64>>, serializer: S) -> Result<S::Ok, S::Error>
    where
        S: Serializer,
    {
        let mut pairs: Vec<(String, &Vec<f64>)> = Vec::with_capacity(map.len());
        for (state, values) in map.iter() {
            pairs.push((encode_state(state), values));
        }
        pairs.serialize(serializer)
    }

    pub fn deserialize<'de, D>(deserializer: D) -> Result<HashMap<Vec<i8>, Vec<f64>>, D::Error>
    where
        D: Deserializer<'de>,
    {
        let pairs: Vec<(String, Vec<f64>)> = Vec::deserialize(deserializer)?;
        let mut map = HashMap::with_capacity(pairs.len());
        for (key, values) in pairs {
            let state = decode_state(&key)
                .map_err(|e| D::Error::custom(format!("invalid state key: {e}")))?;
            map.insert(state, values);
        }
        Ok(map)
    }

    fn encode_state(state: &[i8]) -> String {
        state
            .iter()
            .map(|v| match *v {
                AGENT_MARK => '1',
                OPPONENT_MARK => '2',
                _ => '0',
            })
            .collect()
    }

    fn decode_state(encoded: &str) -> Result<Vec<i8>, &'static str> {
        encoded
            .chars()
            .map(|c| match c {
                '0' => Ok(EMPTY_MARK),
                '1' => Ok(AGENT_MARK),
                '2' => Ok(OPPONENT_MARK),
                _ => Err("unexpected digit in encoded state"),
            })
            .collect()
    }
}
