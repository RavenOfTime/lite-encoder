//! `liteenc`: the lite-encoder command line tool.
//!
//! ffmpeg-shaped on purpose — `-i`, `-c:v`, `-c copy`, and a `probe`
//! subcommand — because that is the muscle memory anyone reaching for this
//! already has. Argument parsing lives in [`args`], and [`run`] decides what
//! to do. The packet loop is in [`convert`], with one stage for each kind of
//! stream it changes, [`encode`] and [`audio`], and the output file in
//! [`output`]. [`cut`] leaves out what is before `-ss` and
//! behind `-t`. Pictures are decoded in [`video`], and [`raw`] writes them as
//! they are. [`subtitles`] are read as a whole and go beside the packets. What it says on the way goes through [`say`].
//!
//! Exit codes are part of the interface; see [`args::USAGE`].

mod about;
mod args;
mod attached;
mod audio;
mod chain;
mod changed;
mod clock;
mod colours;
mod complex;
mod convert;
mod covers;
mod cut;
mod dash;
mod encode;
mod expression;
mod filters;
mod frame_rate;
mod glob;
mod graph;
mod images;
mod inputs;
mod maps;
mod mpeg2;
mod output;
mod programme;
mod progress;
mod raw;
mod run;
mod say;
mod segments;
mod several;
mod sources;
mod sound_filters;
mod stills;
mod subtitles;
mod tee;
mod video;

fn main() {
    let argv: Vec<String> = std::env::args().skip(1).collect();

    let command = match args::parse(&argv) {
        Ok(command) => command,
        Err(e) => {
            say::tell(format_args!("liteenc: {e}\n`liteenc --help` lists all options\n"));
            std::process::exit(run::EXIT_USAGE);
        }
    };

    if verbose(&command) {
        init_logging();
    }
    let jobs = match &command {
        args::Command::Transcode(args) => std::slice::from_ref(args),
        args::Command::Several(jobs) => jobs,
        _ => &[],
    };
    if let Some(first) = jobs.first() {
        say::set_level(first.says);
    }
    for note in jobs.iter().flat_map(|args| &args.notes) {
        say::note!("{note}");
    }

    let code = match run::run(command) {
        Ok(()) => run::EXIT_OK,
        Err(failure) => {
            say::failure(&failure.message);
            failure.code
        }
    };

    // `process::exit` skips the flush that dropping stdout would do, and
    // `probe` output is what a caller is most likely piping somewhere.
    let _ = std::io::Write::flush(&mut std::io::stdout());
    std::process::exit(code);
}

fn verbose(command: &args::Command) -> bool {
    match command {
        args::Command::Probe(a) => a.verbose,
        args::Command::Transcode(a) => a.verbose,
        args::Command::Several(jobs) => jobs.iter().any(|a| a.verbose),
        _ => false,
    }
}

/// Send the crate's `tracing` output to stderr. `RUST_LOG` wins if it is set,
/// so `-v` is a shorthand rather than an override.
fn init_logging() {
    use tracing_subscriber::EnvFilter;
    let filter = EnvFilter::try_from_default_env()
        .unwrap_or_else(|_| EnvFilter::new("lite_encoder=debug,liteenc=debug"));
    tracing_subscriber::fmt()
        .with_env_filter(filter)
        .with_writer(std::io::stderr)
        .init();
}
