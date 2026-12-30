//! The names that ffmpeg has for what the numbers in a picture mean, with the
//! codes of H.273.

use lite_encoder::media::Colour;

const PRIMARIES: &[(&str, u8)] = &[
    ("bt709", 1),
    ("unknown", 2),
    ("unspecified", 2),
    ("bt470m", 4),
    ("bt470bg", 5),
    ("smpte170m", 6),
    ("smpte240m", 7),
    ("film", 8),
    ("bt2020", 9),
    ("smpte428", 10),
    ("smpte431", 11),
    ("smpte432", 12),
    ("ebu3213", 22),
];

const TRANSFERS: &[(&str, u8)] = &[
    ("bt709", 1),
    ("unknown", 2),
    ("unspecified", 2),
    ("gamma22", 4),
    ("bt470m", 4),
    ("gamma28", 5),
    ("bt470bg", 5),
    ("smpte170m", 6),
    ("smpte240m", 7),
    ("linear", 8),
    ("log100", 9),
    ("log316", 10),
    ("iec61966-2-4", 11),
    ("bt1361e", 12),
    ("iec61966-2-1", 13),
    ("bt2020-10", 14),
    ("bt2020-12", 15),
    ("smpte2084", 16),
    ("smpte428", 17),
    ("arib-std-b67", 18),
];

const MATRICES: &[(&str, u8)] = &[
    ("bt709", 1),
    ("unknown", 2),
    ("unspecified", 2),
    ("fcc", 4),
    ("bt470bg", 5),
    ("smpte170m", 6),
    ("smpte240m", 7),
    ("ycgco", 8),
    ("bt2020nc", 9),
    ("bt2020_ncl", 9),
    ("bt2020c", 10),
    ("bt2020_cl", 10),
];

/// What ffmpeg calls the range, the matrix, the primaries and the transfer.
pub fn names(colour: &Colour) -> [&'static str; 4] {
    let name = |names: &[(&'static str, u8)], code: u8| {
        names.iter().find(|(_, known)| *known == code).map_or("unknown", |(name, _)| name)
    };
    let range = match colour.full_range {
        None => "unknown",
        Some(false) => "tv",
        Some(true) => "pc",
    };
    [
        range,
        name(MATRICES, colour.matrix),
        name(PRIMARIES, colour.primaries),
        name(TRANSFERS, colour.transfer),
    ]
}

/// Take in one of the `-color_` options.
pub fn take(colour: &mut Colour, option: &str, name: &str) -> Result<(), String> {
    if option == "-color_range" {
        colour.full_range = Some(match name {
            "tv" | "mpeg" | "limited" | "1" => false,
            "pc" | "jpeg" | "full" | "2" => true,
            _ => return Err(format!("the range is tv or pc, not `{name}`")),
        });
        return Ok(());
    }
    let (names, place) = match option {
        "-color_primaries" => (PRIMARIES, &mut colour.primaries),
        "-color_trc" => (TRANSFERS, &mut colour.transfer),
        _ => (MATRICES, &mut colour.matrix),
    };
    let known = names.iter().find(|(known, code)| *known == name || name.parse() == Ok(*code));
    let (_, code) = known.ok_or_else(|| {
        let names: Vec<&str> = names.iter().map(|(name, _)| *name).collect();
        format!("there is no `{name}`; there are {}", names.join(", "))
    })?;
    *place = *code;
    Ok(())
}

/// What the output says: what was asked for, and for the rest what the pictures
/// have. Fails if they would have to be other pictures for that.
pub fn settle(pictures: Colour, asked: Colour) -> Result<Colour, String> {
    let is_said = |code: u8| code != Colour::UNSPECIFIED;
    // These two are the same.
    let same = |code: u8| if code == 5 { 6 } else { code };
    if is_said(asked.matrix) && is_said(pictures.matrix) && same(asked.matrix) != same(pictures.matrix) {
        return Err(format!(
            "`-colorspace`: the pictures are in {} and are not converted to {} in this build",
            matrix_name(pictures.matrix),
            matrix_name(asked.matrix)
        ));
    }
    let is_full = pictures.full_range.unwrap_or(false);
    if asked.full_range.is_some_and(|full| full != is_full) {
        return Err("`-color_range`: this build does not convert pictures to another range".into());
    }
    let or = |asked, own| if is_said(asked) { asked } else { own };
    Ok(Colour {
        primaries: or(asked.primaries, pictures.primaries),
        transfer: or(asked.transfer, pictures.transfer),
        matrix: or(asked.matrix, pictures.matrix),
        full_range: asked.full_range.or(pictures.full_range),
    })
}

fn matrix_name(code: u8) -> String {
    let known = MATRICES.iter().find(|(_, known)| *known == code);
    known.map_or_else(|| format!("matrix {code}"), |(name, _)| name.to_string())
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn colours_have_names_and_codes() {
        let mut colour = Colour::default();
        for (option, name) in [
            ("-color_primaries", "bt2020"),
            ("-color_trc", "smpte2084"),
            ("-colorspace", "9"),
            ("-color_range", "tv"),
        ] {
            take(&mut colour, option, name).unwrap();
        }
        let all = Colour { primaries: 9, transfer: 16, matrix: 9, full_range: Some(false) };
        assert_eq!(colour, all);
        assert!(take(&mut colour, "-colorspace", "blue").unwrap_err().contains("bt709"));
        assert!(take(&mut colour, "-color_range", "blue").is_err());
    }

    #[test]
    fn what_is_asked_for_goes_over_what_is_there() {
        let of = |matrix, full_range| Colour { matrix, full_range, ..Colour::default() };
        let asked = Colour { primaries: 1, ..of(5, None) };
        let settled = settle(of(6, Some(false)), asked).unwrap();
        assert_eq!((settled.primaries, settled.matrix), (1, 5));
        assert_eq!(settled.full_range, Some(false));
        assert!(settle(of(6, None), of(1, None)).unwrap_err().contains("bt709"));
        assert!(settle(of(2, None), of(1, Some(true))).is_err());
        assert_eq!(settle(of(2, None), of(1, None)).unwrap().matrix, 1);
    }
}
