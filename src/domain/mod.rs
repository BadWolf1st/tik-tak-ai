use rand::prelude::*;

pub const AGENT_MARK: i8 = 1;
pub const OPPONENT_MARK: i8 = -1;
pub const EMPTY_MARK: i8 = 0;

#[derive(Clone, Copy)]
pub enum GameStatus {
    InProgress,
    Draw,
    AgentVictory,
    OpponentVictory,
}

#[derive(Clone, Copy)]
pub enum GameOutcome {
    AgentWin,
    OpponentWin,
    Draw,
}

#[derive(Clone, Copy)]
pub enum OpponentStrategy {
    Random,
    Heuristic,
}

#[derive(Clone)]
pub struct GameRules {
    size: usize,
    winning_lines: Vec<Vec<usize>>,
    corners: Vec<usize>,
    center: Option<usize>,
}

impl GameRules {
    pub fn new(size: usize) -> Self {
        assert!(size >= 3, "board size must be at least 3");
        let mut winning_lines = Vec::new();

        for row in 0..size {
            let mut line = Vec::with_capacity(size);
            for col in 0..size {
                line.push(row * size + col);
            }
            winning_lines.push(line);
        }

        for col in 0..size {
            let mut line = Vec::with_capacity(size);
            for row in 0..size {
                line.push(row * size + col);
            }
            winning_lines.push(line);
        }

        let mut main_diag = Vec::with_capacity(size);
        for idx in 0..size {
            main_diag.push(idx * size + idx);
        }
        winning_lines.push(main_diag);

        let mut anti_diag = Vec::with_capacity(size);
        for idx in 0..size {
            anti_diag.push(idx * size + (size - idx - 1));
        }
        winning_lines.push(anti_diag);

        let board_len = size * size;
        let corners = if size >= 2 {
            vec![0, size - 1, (size - 1) * size, board_len - 1]
        } else {
            vec![0]
        };

        let center = if size % 2 == 1 {
            Some(board_len / 2)
        } else {
            None
        };

        Self {
            size,
            winning_lines,
            corners,
            center,
        }
    }

    pub fn size(&self) -> usize {
        self.size
    }

    pub fn board_len(&self) -> usize {
        self.size * self.size
    }

    pub fn winning_lines(&self) -> &[Vec<usize>] {
        &self.winning_lines
    }

    pub fn corners(&self) -> &[usize] {
        &self.corners
    }

    pub fn center(&self) -> Option<usize> {
        self.center
    }
}

pub fn collect_moves(board: &[i8]) -> Vec<usize> {
    board
        .iter()
        .enumerate()
        .filter_map(|(idx, &cell)| (cell == EMPTY_MARK).then_some(idx))
        .collect()
}

pub fn check_status(board: &[i8], rules: &GameRules) -> GameStatus {
    for line in rules.winning_lines() {
        let sum: i32 = line.iter().map(|&idx| board[idx] as i32).sum();
        if sum == (rules.size() as i32) * (AGENT_MARK as i32) {
            return GameStatus::AgentVictory;
        }
        if sum == (rules.size() as i32) * (OPPONENT_MARK as i32) {
            return GameStatus::OpponentVictory;
        }
    }

    if board.iter().all(|&cell| cell != EMPTY_MARK) {
        GameStatus::Draw
    } else {
        GameStatus::InProgress
    }
}

pub fn choose_opponent_move(
    board: &[i8],
    moves: &[usize],
    rules: &GameRules,
    strategy: OpponentStrategy,
    rng: &mut ThreadRng,
) -> usize {
    match strategy {
        OpponentStrategy::Random => moves[rng.gen_range(0..moves.len())],
        OpponentStrategy::Heuristic => heuristic_opponent_move(board, moves, rules, rng),
    }
}

fn heuristic_opponent_move(
    board: &[i8],
    moves: &[usize],
    rules: &GameRules,
    rng: &mut ThreadRng,
) -> usize {
    for &mv in moves {
        let mut clone = board.to_vec();
        clone[mv] = OPPONENT_MARK;
        if matches!(check_status(&clone, rules), GameStatus::OpponentVictory) {
            return mv;
        }
    }

    for &mv in moves {
        let mut clone = board.to_vec();
        clone[mv] = AGENT_MARK;
        if matches!(check_status(&clone, rules), GameStatus::AgentVictory) {
            return mv;
        }
    }

    if let Some(center) = rules.center()
        && moves.contains(&center)
    {
        return center;
    }

    let corner_choices: Vec<usize> = rules
        .corners()
        .iter()
        .copied()
        .filter(|corner| moves.contains(corner))
        .collect();
    if !corner_choices.is_empty() {
        return corner_choices[rng.gen_range(0..corner_choices.len())];
    }

    moves[rng.gen_range(0..moves.len())]
}
