use proc_macro2::Span;
use quote::quote;
use std::collections::BTreeMap;
use std::env;
use std::fs;
use std::process;
use syn::{Attribute, Fields, Ident, ImplItem, Item, Visibility, parse_quote};

fn is_pub_crate(vis: &Visibility) -> bool {
    match vis {
        Visibility::Restricted(r) => r.path.is_ident("crate"),
        _ => false,
    }
}

fn promote_vis(vis: &mut Visibility, attrs: &mut Vec<Attribute>) {
    if is_pub_crate(vis) {
        *vis = parse_quote!(pub);
        attrs.push(parse_quote!(#[doc(hidden)]));
    }
}

fn promote_fields(fields: &mut Fields) {
    match fields {
        Fields::Named(named) => {
            for field in &mut named.named {
                promote_vis(&mut field.vis, &mut field.attrs);
            }
        }
        Fields::Unnamed(unnamed) => {
            for field in &mut unnamed.unnamed {
                promote_vis(&mut field.vis, &mut field.attrs);
            }
        }
        Fields::Unit => {}
    }
}

fn promote_item(item: &mut Item) {
    match item {
        Item::Const(x) => promote_vis(&mut x.vis, &mut x.attrs),
        Item::Enum(x) => promote_vis(&mut x.vis, &mut x.attrs),
        Item::Fn(x) => promote_vis(&mut x.vis, &mut x.attrs),
        Item::Impl(x) => {
            for impl_item in &mut x.items {
                match impl_item {
                    ImplItem::Const(c) => promote_vis(&mut c.vis, &mut c.attrs),
                    ImplItem::Fn(f) => promote_vis(&mut f.vis, &mut f.attrs),
                    ImplItem::Type(t) => promote_vis(&mut t.vis, &mut t.attrs),
                    _ => {}
                }
            }
        }
        Item::Mod(x) => promote_vis(&mut x.vis, &mut x.attrs),
        Item::Static(x) => promote_vis(&mut x.vis, &mut x.attrs),
        Item::Struct(x) => {
            promote_vis(&mut x.vis, &mut x.attrs);
            promote_fields(&mut x.fields);
        }
        Item::Trait(x) => promote_vis(&mut x.vis, &mut x.attrs),
        Item::TraitAlias(x) => promote_vis(&mut x.vis, &mut x.attrs),
        Item::Type(x) => promote_vis(&mut x.vis, &mut x.attrs),
        Item::Union(x) => {
            promote_vis(&mut x.vis, &mut x.attrs);
            for field in &mut x.fields.named {
                promote_vis(&mut field.vis, &mut field.attrs);
            }
        }
        Item::Use(x) => promote_vis(&mut x.vis, &mut x.attrs),
        _ => {}
    }
}

fn run_promote_mod(input: &str, output: &str) -> Result<(), String> {
    let src = fs::read_to_string(input).map_err(|e| format!("read {input}: {e}"))?;
    let mut file = syn::parse_file(&src).map_err(|e| format!("parse {input}: {e}"))?;
    for item in &mut file.items {
        promote_item(item);
    }
    let rendered = quote!(#file).to_string();
    fs::write(output, rendered).map_err(|e| format!("write {output}: {e}"))
}

struct FacadeSpec {
    layer_deps: BTreeMap<String, String>,
    reexports: Vec<String>,
}

fn run_facade(input: &str, output: &str, spec: &FacadeSpec) -> Result<(), String> {
    let src = fs::read_to_string(input).map_err(|e| format!("read {input}: {e}"))?;
    let mut file = syn::parse_file(&src).map_err(|e| format!("parse {input}: {e}"))?;
    // When internal layers are split out, crate-level `#[expect(...)]` on the
    // monolith `lib.rs` may no longer have a matching warning in the facade.
    file.attrs
        .push(parse_quote!(#![allow(unfulfilled_lint_expectations)]));
    for item in &mut file.items {
        let Item::Mod(m) = item else {
            continue;
        };
        if m.content.is_some() {
            continue;
        }
        let mod_name = m.ident.to_string();
        let Some(crate_name) = spec.layer_deps.get(&mod_name) else {
            continue;
        };
        let attrs = &m.attrs;
        let vis = &m.vis;
        let crate_ident = Ident::new(crate_name, Span::call_site());
        let mod_ident = &m.ident;
        *item = parse_quote! {
            #(#attrs)*
            #vis use #crate_ident as #mod_ident;
        };
    }
    for raw in &spec.reexports {
        let parsed: Item =
            syn::parse_str(raw).map_err(|e| format!("parse reexport `{raw}`: {e}"))?;
        file.items.push(parsed);
    }
    let rendered = quote!(#file).to_string();
    fs::write(output, rendered).map_err(|e| format!("write {output}: {e}"))
}

fn main() {
    let args: Vec<String> = env::args().skip(1).collect();
    if args.len() < 3 {
        eprintln!(
            "usage: rust_layer_tool <promote-mod|facade> <in> <out> [--map mod=crate] [--reexport item]"
        );
        process::exit(2);
    }
    let mode = args[0].as_str();
    let input = args[1].as_str();
    let output = args[2].as_str();

    let result = match mode {
        "promote-mod" => run_promote_mod(input, output),
        "facade" => {
            let mut spec = FacadeSpec {
                layer_deps: BTreeMap::new(),
                reexports: Vec::new(),
            };
            let mut i = 3;
            while i < args.len() {
                match args[i].as_str() {
                    "--map" if i + 1 < args.len() => {
                        let Some((m, c)) = args[i + 1].split_once('=') else {
                            eprintln!("invalid --map argument: {}", args[i + 1]);
                            process::exit(2);
                        };
                        spec.layer_deps.insert(m.to_owned(), c.to_owned());
                        i += 2;
                    }
                    "--reexport" if i + 1 < args.len() => {
                        spec.reexports.push(args[i + 1].clone());
                        i += 2;
                    }
                    other => {
                        eprintln!("unexpected argument: {other}");
                        process::exit(2);
                    }
                }
            }
            run_facade(input, output, &spec)
        }
        other => Err(format!("unknown mode: {other}")),
    };

    if let Err(err) = result {
        eprintln!("rust_layer_tool: {err}");
        process::exit(1);
    }
}
