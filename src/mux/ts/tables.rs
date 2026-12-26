//! The tables that say what is in a transport stream: ISO/IEC 13818-1, 2.4.4,
//! and ETSI EN 300 468 for the one with the service's name.

use crate::Error;

use super::crc::crc32;

pub(crate) const PAT_PID: u16 = 0;
pub(crate) const SDT_PID: u16 = 0x11;
pub(crate) const PMT_PID: u16 = 0x1000;
/// The PID of the first track. The others follow.
pub(crate) const FIRST_PID: u16 = 0x100;

pub(crate) const PAT_TABLE: u8 = 0;
pub(crate) const PMT_TABLE: u8 = 2;
/// The service description table of this stream, not of another one.
const SDT_TABLE: u8 = 0x42;
/// A section of a PAT, PMT or SDT is at most this long, without the three
/// bytes up to its length.
const MAX_SECTION: usize = 1021;

/// The only program there is, and the stream it is in.
const PROGRAM: u16 = 1;
const STREAM: u16 = 1;

/// `descriptor_tag` of the language of a track.
pub(crate) const LANGUAGE: u8 = 0x0a;

/// What a PMT says about one track.
#[derive(Clone)]
pub(crate) struct Entry {
    pub(crate) stream_type: u8,
    pub(crate) pid: u16,
    pub(crate) descriptors: Vec<u8>,
}

/// A 16-bit field of 13 or 12 bits, with ones in the reserved bits above.
fn reserved(ones: u16, value: usize) -> [u8; 2] {
    (ones | value as u16).to_be_bytes()
}

/// A table that is one section: the header that all have, and the CRC.
fn section(table: u8, id: u16, body: &[u8]) -> Result<Vec<u8>, Error> {
    let length = 5 + body.len() + 4;
    if length > MAX_SECTION {
        return Err(Error::Mux("too many tracks for a transport stream's tables".into()));
    }
    let mut out = vec![table];
    // The second bit is 0 in a PAT and a PMT, and 1 in the tables of DVB.
    let ones = if table == SDT_TABLE { 0xf000 } else { 0xb000 };
    out.extend_from_slice(&reserved(ones, length));
    out.extend_from_slice(&id.to_be_bytes());
    // Version 0, which is in force now; section 0, and there is no other.
    out.extend_from_slice(&[0xc1, 0, 0]);
    out.extend_from_slice(body);
    let crc = crc32(&out);
    out.extend_from_slice(&crc.to_be_bytes());
    Ok(out)
}

/// The program association table: where the PMT is.
pub(crate) fn pat() -> Result<Vec<u8>, Error> {
    let body = [PROGRAM.to_be_bytes(), reserved(0xe000, PMT_PID.into())].concat();
    section(PAT_TABLE, STREAM, &body)
}

/// The program map table: what each track is, and which PID has the clock.
pub(crate) fn pmt(clock_pid: u16, entries: &[Entry]) -> Result<Vec<u8>, Error> {
    let mut body = reserved(0xe000, clock_pid.into()).to_vec();
    body.extend_from_slice(&reserved(0xf000, 0)); // no descriptors for the program
    for entry in entries {
        body.push(entry.stream_type);
        body.extend_from_slice(&reserved(0xe000, entry.pid.into()));
        body.extend_from_slice(&reserved(0xf000, entry.descriptors.len()));
        body.extend_from_slice(&entry.descriptors);
    }
    section(PMT_TABLE, PROGRAM, &body)
}

/// The service description table (EN 300 468, 5.2.3): the program's name, and
/// whether it is television or radio.
pub(crate) fn sdt(has_video: bool) -> Result<Vec<u8>, Error> {
    // ETSI TS 101 162 leaves networks from 0xff01 on to private use.
    let mut body = vec![0xff, 0x01, 0xff];
    body.extend_from_slice(&PROGRAM.to_be_bytes());
    body.push(0xfc); // no event information
    let (provider, name) = ("lite-encoder", "Program 1");
    let mut service = vec![if has_video { 1 } else { 2 }];
    for text in [provider, name] {
        service.push(text.len() as u8);
        service.extend_from_slice(text.as_bytes());
    }
    // Running, not scrambled.
    body.extend_from_slice(&reserved(0x8000, service.len() + 2));
    body.push(0x48); // service_descriptor
    body.push(service.len() as u8);
    body.extend_from_slice(&service);
    section(SDT_TABLE, STREAM, &body)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn tables_state_their_length_and_crc() {
        let entry = Entry {
            stream_type: 0x1b,
            pid: 0x100,
            descriptors: vec![5, 4, b'O', b'p', b'u', b's'],
        };
        let pmt = pmt(0x100, &[entry]).unwrap();
        assert_eq!(
            pmt[..23],
            [
                2, 0xb0, 0x18, 0, 1, 0xc1, 0, 0, 0xe1, 0, 0xf0, 0, 0x1b, 0xe1, 0, 0xf0, 6, 5, 4,
                b'O', b'p', b'u', b's'
            ]
        );
        for table in [pat().unwrap(), pmt, sdt(true).unwrap(), sdt(false).unwrap()] {
            let length = usize::from(table[1] & 0xf) << 8 | usize::from(table[2]);
            assert_eq!(table.len(), 3 + length);
            assert_eq!(crc32(&table), 0);
        }
        assert_eq!(pat().unwrap()[8..12], [0, 1, 0xf0, 0]);
    }

    #[test]
    fn a_table_has_a_largest_size() {
        let entries = |count: u16| -> Vec<Entry> {
            let entry = |pid| Entry { stream_type: 3, pid, descriptors: Vec::new() };
            (0..count).map(entry).collect()
        };
        assert!(pmt(1, &entries(201)).is_ok());
        assert!(pmt(1, &entries(202)).is_err());
    }
}
