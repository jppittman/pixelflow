//! Render Vesper's vector wardrobe as RGBA8. No external asset tools required.
#[path = "vesper_wardrobe/drawing.rs"]
mod drawing;

use drawing::{painting, read};
use pixelflow_core::{Kernel, Lattice};
use pixelflow_graphics::{Rgba8, colors::Rgba};

fn k(n: f32) -> Kernel {
    Kernel::constant(n)
}
fn shift(x: &Kernel, n: f32) -> Kernel {
    x.sub(&k(n))
}
fn unit(x: Kernel) -> Kernel {
    x.clamp(&k(0.), &k(1.))
}

macro_rules! layer {
    ($name:literal) => {
        include_str!(concat!("vesper_wardrobe/layers/", $name, ".paths"))
    };
}

struct Outfit {
    boots: &'static str,
    far_shoulder: &'static str,
    forearm: &'static str,
    skirt: &'static str,
    chest: &'static str,
    belt: &'static str,
    near_shoulder: &'static str,
    near_cuff: &'static str,
}

const STARTER: Outfit = Outfit {
    boots: layer!("boot-cuffs"),
    far_shoulder: layer!("far-sleeve"),
    forearm: layer!("far-cuff"),
    skirt: layer!("riding-skirt"),
    chest: layer!("jacket"),
    belt: layer!("belt"),
    near_shoulder: layer!("near-sleeve"),
    near_cuff: layer!("near-cuff"),
};
const PLATE: Outfit = Outfit {
    boots: layer!("greaves"),
    far_shoulder: layer!("far-pauldron"),
    forearm: layer!("far-vambrace"),
    skirt: layer!("sun-skirt"),
    chest: layer!("breastplate"),
    belt: layer!("fauld"),
    near_shoulder: layer!("near-pauldron"),
    near_cuff: layer!("near-vambrace"),
};
const HANDS: [&str; 4] = [
    layer!("hand"),
    layer!("windup"),
    layer!("strike"),
    layer!("follow"),
];

impl Outfit {
    fn layers(&self, hand: &'static str) -> [&'static str; 18] {
        [
            layer!("ponytail"),
            layer!("mantle"),
            layer!("lining"),
            layer!("leggings"),
            layer!("boots"),
            self.boots,
            layer!("casting-arm"),
            self.far_shoulder,
            layer!("casting-forearm"),
            self.forearm,
            hand,
            layer!("neck"),
            self.skirt,
            self.chest,
            self.belt,
            layer!("left-arm"),
            self.near_shoulder,
            self.near_cuff,
        ]
    }

    fn portrait(&self, hand: &'static str, scale: f32) -> Rgba {
        let layers: Vec<_> = self.layers(hand).into_iter().flat_map(read).collect();
        let body = painting(&layers, scale, [0., 0.], Rgba::rgb(0x302336));
        const HEAD: f32 = 1254. / 60.;
        painting(
            &read(layer!("head")),
            scale / HEAD,
            [-109. * HEAD, -13. * HEAD],
            body,
        )
    }
}

fn main() -> std::io::Result<()> {
    let mut args = std::env::args().skip(1);
    let outfit = match args.next().as_deref() {
        Some("starter") => STARTER,
        Some("plate") => PLATE,
        _ => panic!("choose starter or plate"),
    };
    let pose: usize = args
        .next()
        .expect("missing hand pose 0..3")
        .parse()
        .expect("invalid pose");
    let output = args.next().expect("missing output.rgba");
    assert!(args.next().is_none(), "unexpected argument");
    let hand = HANDS.get(pose).expect("hand pose must be 0..3");
    let portrait = outfit.portrait(hand, 2.);
    let [x, y] = [Kernel::x(), Kernel::y()].map(|p| p.add(&k(0.5)));
    let image = Lattice::frame(560, 640).bake(&portrait.at(x, y).packed_for::<Rgba8>());
    let bytes: Vec<_> = image
        .expect("bake packed words")
        .iter()
        .flat_map(|p| p.to_le_bytes())
        .collect();
    std::fs::write(output, bytes)
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn all_paints_are_closed_and_every_outfit_shares_the_body() {
        let mut pieces = std::collections::BTreeSet::new();
        for outfit in [STARTER, PLATE] {
            for hand in HANDS {
                pieces.extend(outfit.layers(hand));
            }
        }
        pieces.insert(layer!("head"));
        assert_eq!(pieces.len(), 30);
        for source in pieces {
            assert!(!read(source).is_empty());
        }
    }
}
