//! Languages: the three letters of ISO 639-2 that most containers have, and the
//! tags of BCP 47 (RFC 5646), such as `pt-BR`, that newer ones have as well.
//!
//! In a [`TrackInfo`](super::TrackInfo) stand three letters, or a tag where that
//! says more than which language it is.

/// ISO 639-1 and ISO 639-2, from the list of the Library of Congress. Where that
/// has two codes for a language, this is the bibliographic one, which Matroska
/// asks for and most programs write.
const LANGUAGES: &str = "\
    aa aar ab abk ae ave af afr ak aka am amh an arg ar ara as asm av ava ay aym az aze ba bak \
    be bel bg bul bh bih bi bis bm bam bn ben bo tib br bre bs bos ca cat ce che ch cha co cos \
    cr cre cs cze cu chu cv chv cy wel da dan de ger dv div dz dzo ee ewe el gre en eng eo epo \
    es spa et est eu baq fa per ff ful fi fin fj fij fo fao fr fre fy fry ga gle gd gla gl glg \
    gn grn gu guj gv glv ha hau he heb hi hin ho hmo hr hrv ht hat hu hun hy arm hz her ia ina \
    id ind ie ile ig ibo ii iii ik ipk io ido is ice it ita iu iku ja jpn jv jav ka geo kg kon \
    ki kik kj kua kk kaz kl kal km khm kn kan ko kor kr kau ks kas ku kur kv kom kw cor ky kir \
    la lat lb ltz lg lug li lim ln lin lo lao lt lit lu lub lv lav mg mlg mh mah mi mao mk mac \
    ml mal mn mon mr mar ms may mt mlt my bur na nau nb nob nd nde ne nep ng ndo nl dut nn nno \
    no nor nr nbl nv nav ny nya oc oci oj oji om orm or ori os oss pa pan pi pli pl pol ps pus \
    pt por qu que rm roh rn run ro rum ru rus rw kin sa san sc srd sd snd se sme sg sag si sin \
    sk slo sl slv sm smo sn sna so som sq alb sr srp ss ssw st sot su sun sv swe sw swa ta tam \
    te tel tg tgk th tha ti tir tk tuk tl tgl tn tsn to ton tr tur ts tso tt tat tw twi ty tah \
    ug uig uk ukr ur urd uz uzb ve ven vi vie vo vol wa wln wo wol xh xho yi yid yo yor za zha \
    zh chi zu zul";

/// How a track's language is written: `eng` for `en`, `EN` or `eng`, and `pt-BR`
/// as it is. `None` for what isn't a language, or says that nobody knows it.
pub fn read(text: &str) -> Option<String> {
    let text = text.trim();
    let mut parts = text.split('-');
    let code = three_letters(parts.next()?)?;
    let mut has_more = false;
    for part in parts {
        if part.is_empty() || part.len() > 8 || !part.bytes().all(|b| b.is_ascii_alphanumeric()) {
            return Some(code);
        }
        has_more = true;
    }
    Some(if has_more && text.len() <= 64 { text.to_string() } else { code })
}

/// The languages that have two codes in ISO 639-2: the bibliographic one, and the one
/// for all other uses, which MP4 files have.
const TWICE: &str = "\
    alb sqi arm hye baq eus bur mya chi zho cze ces dut nld fre fra geo kat ger deu gre ell \
    ice isl mac mkd mao mri may msa per fas rum ron slo slk tib bod wel cym";

/// Whether two names stand for the same language, such as `fr`, `fre` and `fra`. One with
/// more to say, such as `pt-BR`, is only the same as itself.
pub fn is_same(a: &str, b: &str) -> bool {
    let bibliographic = |text: &str| {
        let own = read(text)?;
        let mut words = TWICE.split_ascii_whitespace();
        while let (Some(first), Some(second)) = (words.next(), words.next()) {
            if own == second {
                return Some(first.to_string());
            }
        }
        Some(own)
    };
    a == b || bibliographic(a).is_some_and(|a| bibliographic(b) == Some(a))
}

/// The three letters of a language from [`read`].
pub(crate) fn code(language: &str) -> Option<[u8; 3]> {
    let code = three_letters(language.split('-').next()?)?;
    code.as_bytes().try_into().ok()
}

/// The tag, if it says more than which language it is.
pub(crate) fn tag(language: &str) -> Option<&str> {
    language.contains('-').then_some(language)
}

/// The languages of old QuickTime files, by their number there: 0 to 94, and from
/// 128 on.
const MACINTOSH: [&str; 2] = [
    "eng fre ger ita dut swe spa dan por nor heb jpn ara fin gre ice mlt tur hrv chi urd hin tha \
    kor lit pol hun est lav smi fao per rus chi dut gle alb rum cze slo slv yid srp mac bul ukr \
    bel uzb kaz aze aze arm geo rum kir tgk tuk mon mon pus kur kas snd tib nep san mar ben asm \
    guj pan ori mal kan tam tel sin bur khm lao vie ind tgl may may amh tir orm som swa kin run \
    nya mlg epo",
    "wel baq cat lat que grn aym tat uig dzo jav",
];

/// The three letters in 16 bits that MP4 has for a language: 5 bits for each, from
/// 1 on. Smaller numbers are those of old QuickTime files.
pub(crate) fn unpack(code: u16) -> Option<String> {
    if code < 0x400 {
        let (list, first) = if code < 128 { (MACINTOSH[0], 0) } else { (MACINTOSH[1], 128) };
        return list.split_ascii_whitespace().nth(usize::from(code - first)).map(str::to_string);
    }
    let letters = [code >> 10, code >> 5, code].map(|bits| (bits & 0x1f) as u8 + 0x60);
    read(std::str::from_utf8(&letters).ok()?)
}

/// The same the other way round.
pub(crate) fn pack(language: Option<&str>) -> u16 {
    let code = language.and_then(code).unwrap_or(*b"und");
    code.iter().fold(0, |sum, letter| sum << 5 | u16::from(letter - 0x60))
}

/// `None` for three letters that stand for no language.
fn three_letters(code: &str) -> Option<String> {
    let code = code.to_ascii_lowercase();
    if !code.bytes().all(|byte| byte.is_ascii_lowercase()) {
        return None;
    }
    match code.len() {
        2 => {
            let mut words = LANGUAGES.split_ascii_whitespace();
            while let (Some(short), Some(long)) = (words.next(), words.next()) {
                if short == code {
                    return Some(long.to_string());
                }
            }
            None
        }
        3 => Some(code).filter(|code| code != "und"),
        _ => None,
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn the_same_language_has_several_names() {
        for (a, b) in [("fr", "fra"), ("fre", "fra"), ("DE", "deu"), ("eng", "en"), ("pt-BR", "pt-BR")] {
            assert!(is_same(a, b) && is_same(b, a), "{a} {b}");
        }
        for (a, b) in [("fr", "de"), ("pt", "pt-BR"), ("und", "eng"), ("", "eng"), ("nld", "dan")] {
            assert!(!is_same(a, b) && !is_same(b, a), "{a} {b}");
        }
        assert_eq!(TWICE.split_ascii_whitespace().count(), 40);
    }

    #[test]
    fn languages_get_three_letters_and_tags_with_more_stay() {
        let cases = [
            ("en", Some("eng")),
            ("EN", Some("eng")),
            ("ger", Some("ger")),
            ("deu", Some("deu")),
            (" fr ", Some("fre")),
            ("zu", Some("zul")),
            ("pt-BR", Some("pt-BR")),
            ("zh-Hant-TW", Some("zh-Hant-TW")),
            ("en-", Some("eng")),
            ("en-\u{fc}", Some("eng")),
            ("und", None),
            ("und-Latn", None),
            ("xx", None),
            ("English", None),
            ("", None),
            ("1", None),
        ];
        for (text, language) in cases {
            assert_eq!(read(text).as_deref(), language, "{text}");
        }
        assert_eq!((code("pt-BR"), tag("pt-BR")), (Some(*b"por"), Some("pt-BR")));
        assert_eq!((code("ger"), tag("ger")), (Some(*b"ger"), None));

        let words: Vec<&str> = LANGUAGES.split_ascii_whitespace().collect();
        assert_eq!(words.len(), 2 * 184);
        assert!(words.chunks(2).all(|pair| pair[0].len() == 2 && pair[1].len() == 3));
        assert!(words.chunks(2).map(|pair| pair[0]).is_sorted());
    }

    #[test]
    fn sixteen_bits_are_enough_for_a_language() {
        assert_eq!((pack(None), pack(Some("ger")), pack(Some("en-US"))), (0x55c4, 0x1cb2, 0x15c7));
        let read = |code: u16| unpack(code).unwrap_or_default();
        assert_eq!([0x55c4, 0x1cb2, 0x15c7, 0x7fff, 0x400].map(read), ["", "ger", "eng", "", ""]);
        // Those of QuickTime, at the ends of its lists.
        assert_eq!([0, 2, 94, 95, 127, 128, 138, 139].map(read), ["eng", "ger", "epo", "", "", "wel", "jav", ""]);
        for list in MACINTOSH {
            assert!(list.split_ascii_whitespace().all(|code| super::read(code).as_deref() == Some(code)));
        }
    }
}
