mod agent;
mod application;
mod domain;
mod ui;

use agent::QLearningAgent;
use application::{TrainingConfig, evaluate_agent, train_agent};
use domain::GameRules;
use rand::prelude::*;
use std::{
    env,
    io::{self, Write},
    path::{Path, PathBuf},
};
use ui::{play_against_human, prompt_starting_player};

fn main() {
    if let Err(err) = real_main() {
        eprintln!("Ошибка: {err}");
        std::process::exit(1);
    }
}

fn real_main() -> Result<(), Box<dyn std::error::Error>> {
    let mut args: Vec<String> = env::args().skip(1).collect();
    if args.is_empty() {
        print_usage();
        return Ok(());
    }

    let command = args.remove(0);
    match command.as_str() {
        "train" => {
            let config = parse_training_args(&args)?;
            let rules = GameRules::new(config.board_size);
            let model_path = model_path(config.board_size);
            let mut agent = load_or_default(&model_path, config.board_size);
            let mut rng = thread_rng();
            println!(
                "Training on {}×{} board: {} episodes vs random, {} episodes vs heuristic.",
                config.board_size, config.board_size, config.train_random, config.train_heuristic
            );
            let stats = train_agent(&mut agent, &rules, &config, &mut rng);
            println!(
                "Training completed. Distribution → {}",
                stats.summary(config.total_training())
            );
            if config.evaluation_games > 0 {
                let eval = evaluate_agent(&mut agent, &rules, config.evaluation_games, &mut rng);
                println!(
                    "Evaluation vs heuristic opponent on {} games → {}",
                    config.evaluation_games,
                    eval.summary(config.evaluation_games)
                );
            }
            println!("Saving model...");
            agent.save_with_progress(&model_path, |progress| {
                print!("\rSaving model: {:6.2}%", progress);
                let _ = io::stdout().flush();
            })?;
            println!("\rSaving model: 100.00%");
            println!("Model saved to `{}`.", model_path.display());
        }
        "eval" => {
            let (games, board_size) = parse_eval_args(&args)?;
            let model_path = model_path(board_size);
            let mut agent = QLearningAgent::load(&model_path)?;
            if agent.board_size != board_size {
                return Err(format!(
                    "Модель обучена для доски {}×{}, но запрошен размер {}×{}",
                    agent.board_size, agent.board_size, board_size, board_size
                )
                .into());
            }
            let rules = GameRules::new(board_size);
            let mut rng = thread_rng();
            let stats = evaluate_agent(&mut agent, &rules, games, &mut rng);
            println!(
                "Evaluation vs heuristic opponent on {} games → {}",
                games,
                stats.summary(games)
            );
        }
        "play" => {
            let board_size = parse_board_size_arg(args.first())?;
            let rules = GameRules::new(board_size);
            let model_path = model_path(board_size);
            let mut agent = load_or_default(&model_path, board_size);
            if agent.board_size != board_size {
                agent = QLearningAgent::new(board_size, 0.1, 0.9);
            }
            let starting_player = prompt_starting_player()?;
            play_against_human(&mut agent, &rules, starting_player)?;
            agent.save(&model_path)?;
        }
        _ => {
            print_usage();
        }
    }
    Ok(())
}

fn print_usage() {
    println!("Использование:");
    println!("  cargo run -- train [random_eps] [heuristic_eps] [eval_games] [board_size]");
    println!("  cargo run -- eval [games] [board_size]");
    println!("  cargo run -- play [board_size]");
    println!();
    println!("По умолчанию используется доска 3×3. Для режима 5×5 передайте board_size=5.");
}

fn parse_training_args(args: &[String]) -> Result<TrainingConfig, Box<dyn std::error::Error>> {
    let train_random = args
        .first()
        .and_then(|v| v.parse::<usize>().ok())
        .unwrap_or(500_000);
    let train_heuristic = args
        .get(1)
        .and_then(|v| v.parse::<usize>().ok())
        .unwrap_or(1_000_000);
    let evaluation_games = args
        .get(2)
        .and_then(|v| v.parse::<usize>().ok())
        .unwrap_or(5_000);
    let board_size = parse_board_size_arg(args.get(3))?;
    Ok(TrainingConfig::new(
        train_random,
        train_heuristic,
        evaluation_games,
        board_size,
    ))
}

fn parse_eval_args(args: &[String]) -> Result<(usize, usize), Box<dyn std::error::Error>> {
    let games = args
        .first()
        .and_then(|v| v.parse::<usize>().ok())
        .unwrap_or(1_000);
    let board_size = parse_board_size_arg(args.get(1))?;
    Ok((games, board_size))
}

fn parse_board_size_arg(arg: Option<&String>) -> Result<usize, Box<dyn std::error::Error>> {
    let size = arg.and_then(|v| v.parse::<usize>().ok()).unwrap_or(3);
    if !(size == 3 || size == 5) {
        return Err("поддерживаются размеры доски 3 и 5".into());
    }
    Ok(size)
}

fn model_path(size: usize) -> PathBuf {
    if size == 3 {
        PathBuf::from("q_table.json")
    } else {
        PathBuf::from(format!("q_table_{size}x{size}.json"))
    }
}

fn load_or_default(path: &Path, board_size: usize) -> QLearningAgent {
    match QLearningAgent::load(path) {
        Ok(agent) if agent.board_size == board_size => agent,
        Ok(agent) => {
            eprintln!(
                "Модель `{}` предназначена для доски {}×{}. Создана новая модель.",
                path.display(),
                agent.board_size,
                agent.board_size
            );
            QLearningAgent::new(board_size, 0.1, 0.9)
        }
        Err(_) => QLearningAgent::new(board_size, 0.1, 0.9),
    }
}
