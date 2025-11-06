use crate::{
    agent::QLearningAgent,
    domain::{
        AGENT_MARK, EMPTY_MARK, GameOutcome, GameRules, GameStatus, OPPONENT_MARK,
        OpponentStrategy, check_status, choose_opponent_move, collect_moves,
    },
};
use rand::prelude::*;

const WIN_REWARD: f64 = 1.0;
const DRAW_REWARD: f64 = 0.0;
const LOSS_REWARD: f64 = -1.0;
const STEP_PENALTY: f64 = -0.05;
const EPSILON_START: f64 = 1.0;
const EPSILON_END: f64 = 0.05;
const EPSILON_DECAY_STEPS: f64 = 800_000.0;

#[derive(Clone, Copy)]
pub struct TrainingConfig {
    pub train_random: usize,
    pub train_heuristic: usize,
    pub evaluation_games: usize,
    pub board_size: usize,
}

impl TrainingConfig {
    pub fn new(
        train_random: usize,
        train_heuristic: usize,
        evaluation_games: usize,
        board_size: usize,
    ) -> Self {
        Self {
            train_random,
            train_heuristic,
            evaluation_games,
            board_size,
        }
    }

    pub fn total_training(&self) -> usize {
        self.train_random + self.train_heuristic
    }
}

#[derive(Default)]
pub struct Stats {
    pub wins: usize,
    pub losses: usize,
    pub draws: usize,
}

impl Stats {
    pub fn record(&mut self, outcome: GameOutcome) {
        match outcome {
            GameOutcome::AgentWin => self.wins += 1,
            GameOutcome::OpponentWin => self.losses += 1,
            GameOutcome::Draw => self.draws += 1,
        }
    }

    pub fn summary(&self, total: usize) -> String {
        if total == 0 {
            return "no games played".into();
        }
        let total_f = total as f64;
        format!(
            "wins: {} ({:.1}%), draws: {} ({:.1}%), losses: {} ({:.1}%)",
            self.wins,
            self.wins as f64 / total_f * 100.0,
            self.draws,
            self.draws as f64 / total_f * 100.0,
            self.losses,
            self.losses as f64 / total_f * 100.0
        )
    }
}

pub fn train_agent(
    agent: &mut QLearningAgent,
    rules: &GameRules,
    config: &TrainingConfig,
    rng: &mut ThreadRng,
) -> Stats {
    let mut stats = Stats::default();
    for episode in 0..config.total_training() {
        let epsilon = epsilon_for_episode(episode);
        let strategy = if episode < config.train_random {
            OpponentStrategy::Random
        } else {
            OpponentStrategy::Heuristic
        };
        let outcome = play_episode(agent, rules, strategy, epsilon, rng, true);
        stats.record(outcome);
        if (episode + 1) % 100_000 == 0 {
            println!("  episode {} → {}", episode + 1, stats.summary(episode + 1));
        }
    }
    stats
}

pub fn evaluate_agent(
    agent: &mut QLearningAgent,
    rules: &GameRules,
    games: usize,
    rng: &mut ThreadRng,
) -> Stats {
    let mut stats = Stats::default();
    for _ in 0..games {
        let outcome = play_episode(agent, rules, OpponentStrategy::Heuristic, 0.0, rng, false);
        stats.record(outcome);
    }
    stats
}

pub fn play_episode(
    agent: &mut QLearningAgent,
    rules: &GameRules,
    strategy: OpponentStrategy,
    epsilon: f64,
    rng: &mut ThreadRng,
    learn: bool,
) -> GameOutcome {
    let mut board = vec![EMPTY_MARK; rules.board_len()];

    loop {
        let state_snapshot = board.clone();
        let available = collect_moves(&board);
        if available.is_empty() {
            return GameOutcome::Draw;
        }
        let action = agent.select_action(&state_snapshot, &available, epsilon, rng);
        board[action] = AGENT_MARK;

        let mut reward = STEP_PENALTY;
        let mut done = false;
        let mut outcome = GameOutcome::Draw;
        let mut next_state: Option<Vec<i8>> = None;
        let mut next_moves: Vec<usize> = Vec::new();

        match check_status(&board, rules) {
            GameStatus::AgentVictory => {
                reward = WIN_REWARD;
                done = true;
                outcome = GameOutcome::AgentWin;
            }
            GameStatus::Draw => {
                reward = DRAW_REWARD;
                done = true;
                outcome = GameOutcome::Draw;
            }
            GameStatus::OpponentVictory => {
                unreachable!("opponent cannot win immediately after agent move")
            }
            GameStatus::InProgress => {
                let opp_moves = collect_moves(&board);
                let opp_move = choose_opponent_move(&board, &opp_moves, rules, strategy, rng);
                board[opp_move] = OPPONENT_MARK;
                match check_status(&board, rules) {
                    GameStatus::OpponentVictory => {
                        reward = LOSS_REWARD;
                        done = true;
                        outcome = GameOutcome::OpponentWin;
                    }
                    GameStatus::Draw => {
                        reward = DRAW_REWARD;
                        done = true;
                        outcome = GameOutcome::Draw;
                    }
                    GameStatus::AgentVictory => unreachable!("agent already moved this turn"),
                    GameStatus::InProgress => {
                        next_state = Some(board.clone());
                        next_moves = collect_moves(&board);
                    }
                }
            }
        }

        agent.update(
            &state_snapshot,
            action,
            reward,
            next_state.as_deref(),
            &next_moves,
            learn,
        );

        if done {
            return outcome;
        }
    }
}

fn epsilon_for_episode(episode: usize) -> f64 {
    if (episode as f64) >= EPSILON_DECAY_STEPS {
        EPSILON_END
    } else {
        let ratio = 1.0 - (episode as f64) / EPSILON_DECAY_STEPS;
        EPSILON_END + (EPSILON_START - EPSILON_END) * ratio
    }
}
