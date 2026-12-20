//! Dump H.265 VPS, SPS, PPS and slice segment headers for comparison with
//! ffmpeg's `trace_headers` filter.
//!
//! Usage: cargo run --example hevc_headers -- FILE
//!
//! Prints each header title, then one `POSITION NAME = VALUE` line per
//! field, in file order. A NAL unit that fails to parse prints
//! `error: MESSAGE` and the dump continues with the next one.

use lite_encoder::codec::h265::annexb::nal_units;
use lite_encoder::codec::h265::nal::NalHeader;
use lite_encoder::codec::h265::params::{dump_parameter_set, ParameterSets};
use lite_encoder::codec::h265::slice::parse_slice_header;

fn main() {
    let path = match std::env::args().nth(1) {
        Some(path) => path,
        None => {
            eprintln!("usage: hevc_headers FILE");
            std::process::exit(1);
        }
    };
    let data = match std::fs::read(&path) {
        Ok(data) => data,
        Err(e) => {
            eprintln!("cannot read '{path}': {e}");
            std::process::exit(1);
        }
    };

    let mut sets = ParameterSets::new();
    for nal in nal_units(&data) {
        let Some(header) = NalHeader::parse(nal) else {
            continue;
        };
        if header.nuh_layer_id != 0 {
            continue;
        }
        match header.nal_unit_type {
            32..=34 => match dump_parameter_set(nal, &mut sets) {
                Ok(Some((title, fields))) => {
                    println!("{title}");
                    for field in fields {
                        println!("{} {} = {}", field.position, field.name, field.value);
                    }
                }
                Ok(None) => {}
                Err(e) => {
                    println!("error: {e}");
                }
            },
            0..=21 => match parse_slice_header(nal, &sets, true) {
                Ok((_, fields)) => {
                    println!("Slice Segment Header");
                    for field in fields {
                        println!("{} {} = {}", field.position, field.name, field.value);
                    }
                }
                Err(e) => {
                    println!("error: {e}");
                }
            },
            _ => {}
        }
    }
}
