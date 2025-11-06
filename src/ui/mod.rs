use crate::{
    agent::QLearningAgent,
    domain::{
        AGENT_MARK, EMPTY_MARK, GameRules, GameStatus, OPPONENT_MARK, check_status, collect_moves,
    },
};
use crossterm::{
    event::{self, Event, KeyCode},
    execute,
    terminal::{EnterAlternateScreen, LeaveAlternateScreen, disable_raw_mode, enable_raw_mode},
};
use rand::prelude::*;
use ratatui::{
    Frame, Terminal,
    backend::CrosstermBackend,
    layout::{Alignment, Constraint, Direction, Layout},
    style::{Color, Modifier, Style},
    text::{Line, Span},
    widgets::{Block, Borders, Paragraph},
};
use std::{
    io::{self, Stdout, Write},
    time::Duration,
};

#[derive(Clone, Copy)]
pub enum PlayerTurn {
    Agent,
    Human,
}

pub fn prompt_starting_player() -> Result<PlayerTurn, Box<dyn std::error::Error>> {
    println!("Кто ходит первым? (1 — агент, 2 — человек) [по умолчанию: агент]:");
    print!("> ");
    io::stdout().flush()?;
    let mut input = String::new();
    io::stdin().read_line(&mut input)?;
    let trimmed = input.trim();
    if trimmed == "2" || trimmed.eq_ignore_ascii_case("человек") {
        Ok(PlayerTurn::Human)
    } else {
        Ok(PlayerTurn::Agent)
    }
}

pub fn play_against_human(
    agent: &mut QLearningAgent,
    rules: &GameRules,
    starting_player: PlayerTurn,
) -> Result<(), Box<dyn std::error::Error>> {
    enable_raw_mode()?;
    let mut stdout = io::stdout();
    execute!(stdout, EnterAlternateScreen)?;
    let backend = CrosstermBackend::new(stdout);
    let mut terminal = Terminal::new(backend)?;
    terminal.hide_cursor()?;

    let result = run_game_loop(agent, rules, starting_player, &mut terminal);

    disable_raw_mode().ok();
    execute!(terminal.backend_mut(), LeaveAlternateScreen).ok();
    terminal.show_cursor().ok();

    result.map_err(|e| e.into())
}

struct PlayState {
    board: Vec<i8>,
    cursor: usize,
    turn: PlayerTurn,
    message: String,
    game_over: bool,
    starting_player: PlayerTurn,
}

impl PlayState {
    fn new(rules: &GameRules, starting_player: PlayerTurn) -> Self {
        let mut state = Self {
            board: vec![EMPTY_MARK; rules.board_len()],
            cursor: 0,
            turn: starting_player,
            message: String::new(),
            game_over: false,
            starting_player,
        };

        state.cursor = rules.center().unwrap_or(0);
        state.message = match starting_player {
            PlayerTurn::Agent => "Агент делает первый ход...".into(),
            PlayerTurn::Human => "Ваш ход. Стрелки — выбор клетки, Enter — поставить.".into(),
        };
        state
    }
}

fn run_game_loop(
    agent: &mut QLearningAgent,
    rules: &GameRules,
    starting_player: PlayerTurn,
    terminal: &mut Terminal<CrosstermBackend<Stdout>>,
) -> io::Result<()> {
    let mut state = PlayState::new(rules, starting_player);
    let mut rng = thread_rng();

    loop {
        if !state.game_over && matches!(state.turn, PlayerTurn::Agent) {
            let moves = collect_moves(&state.board);
            if moves.is_empty() {
                state.game_over = true;
                state.message = "Ничья!".into();
            } else {
                let action = agent.select_action(&state.board, &moves, 0.0, &mut rng);
                state.board[action] = AGENT_MARK;
                match check_status(&state.board, rules) {
                    GameStatus::AgentVictory => {
                        state.game_over = true;
                        state.message =
                            "Агент победил. Нажмите r для рестарта или q для выхода.".into();
                    }
                    GameStatus::Draw => {
                        state.game_over = true;
                        state.message = "Ничья. Нажмите r для рестарта или q для выхода.".into();
                    }
                    GameStatus::OpponentVictory => unreachable!(),
                    GameStatus::InProgress => {
                        state.turn = PlayerTurn::Human;
                        state.message =
                            "Ваш ход. Стрелки — выбор клетки, Enter — поставить.".into();
                    }
                }
            }
        }

        terminal.draw(|f| draw_ui(f, &state, rules))?;

        if state.game_over {
            if let Event::Key(key) = event::read()? {
                match key.code {
                    KeyCode::Char('q') | KeyCode::Esc => return Ok(()),
                    KeyCode::Char('r') => {
                        state = PlayState::new(rules, state.starting_player);
                    }
                    _ => {}
                }
            }
            continue;
        }

        if !matches!(state.turn, PlayerTurn::Human) {
            continue;
        }

        if event::poll(Duration::from_millis(250))?
            && let Event::Key(key) = event::read()?
        {
            match key.code {
                KeyCode::Char('q') | KeyCode::Esc => return Ok(()),
                KeyCode::Char('r') => {
                    state = PlayState::new(rules, state.starting_player);
                }
                KeyCode::Left => {
                    if !state.cursor.is_multiple_of(rules.size()) {
                        state.cursor -= 1;
                    }
                }
                KeyCode::Right => {
                    if state.cursor % rules.size() < rules.size() - 1 {
                        state.cursor += 1;
                    }
                }
                KeyCode::Up => {
                    if state.cursor >= rules.size() {
                        state.cursor -= rules.size();
                    }
                }
                KeyCode::Down => {
                    if state.cursor + rules.size() < rules.board_len() {
                        state.cursor += rules.size();
                    }
                }
                KeyCode::Enter | KeyCode::Char(' ') => {
                    if state.board[state.cursor] == EMPTY_MARK {
                        state.board[state.cursor] = OPPONENT_MARK;
                        match check_status(&state.board, rules) {
                            GameStatus::OpponentVictory => {
                                state.game_over = true;
                                state.message =
                                    "Вы победили! Нажмите r для рестарта или q для выхода.".into();
                            }
                            GameStatus::Draw => {
                                state.game_over = true;
                                state.message =
                                    "Ничья. Нажмите r для рестарта или q для выхода.".into();
                            }
                            GameStatus::AgentVictory => unreachable!(),
                            GameStatus::InProgress => {
                                state.turn = PlayerTurn::Agent;
                                state.message = "Агент думает...".into();
                            }
                        }
                    }
                }
                _ => {}
            }
        }
    }
}

fn draw_ui(f: &mut Frame<'_>, state: &PlayState, rules: &GameRules) {
    let board_lines = build_board_lines(state, rules);
    let board_height = board_lines.len() as u16;

    let chunks = Layout::default()
        .direction(Direction::Vertical)
        .margin(1)
        .constraints(
            [
                Constraint::Length(board_height + 2),
                Constraint::Length(3),
                Constraint::Length(4),
            ]
            .as_ref(),
        )
        .split(f.size());

    let board_widget = Paragraph::new(board_lines)
        .alignment(Alignment::Center)
        .block(
            Block::default()
                .title("Крестики-нолики")
                .borders(Borders::ALL),
        );
    f.render_widget(board_widget, chunks[0]);

    let info = Paragraph::new(Line::from(state.message.clone()))
        .block(Block::default().title("Статус").borders(Borders::ALL));
    f.render_widget(info, chunks[1]);

    let help = Paragraph::new(vec![
        Line::from("Стрелки — перемещение курсора, Enter/Space — ход."),
        Line::from("r — рестарт партии, q/Esc — выход."),
    ])
    .block(Block::default().title("Управление").borders(Borders::ALL));
    f.render_widget(help, chunks[2]);
}

fn build_board_lines(state: &PlayState, rules: &GameRules) -> Vec<Line<'static>> {
    let mut lines: Vec<Line> = Vec::new();
    let cell_width = 3;
    let separator_segment = "─".repeat(cell_width);

    for row in 0..rules.size() {
        let mut spans: Vec<Span> = Vec::new();
        for col in 0..rules.size() {
            let idx = row * rules.size() + col;
            if col > 0 {
                spans.push(Span::raw("│"));
            }

            let is_cursor =
                idx == state.cursor && !state.game_over && matches!(state.turn, PlayerTurn::Human);
            let symbol = match state.board[idx] {
                AGENT_MARK => "X",
                OPPONENT_MARK => "O",
                _ if is_cursor => "•",
                _ => " ",
            };
            let style = if is_cursor {
                Style::default()
                    .fg(Color::Black)
                    .bg(Color::Yellow)
                    .add_modifier(Modifier::BOLD)
            } else {
                Style::default()
            };
            spans.push(Span::styled(format!(" {symbol} "), style));
        }
        lines.push(Line::from(spans));
        if row < rules.size() - 1 {
            let mut sep = String::new();
            for col in 0..rules.size() {
                if col > 0 {
                    sep.push('┼');
                }
                sep.push_str(&separator_segment);
            }
            lines.push(Line::from(vec![Span::raw(sep)]));
        }
    }

    lines
}
