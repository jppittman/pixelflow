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

fn run_promote_mod(input: &str, output: &str, rustfmt: &std::path::Path) -> Result<(), String> {
    let src = fs::read_to_string(input).map_err(|e| format!("read {input}: {e}"))?;
    let mut file = syn::parse_file(&src).map_err(|e| format!("parse {input}: {e}"))?;
    for item in &mut file.items {
        promote_item(item);
    }
    let rendered = quote!(#file).to_string();
    fs::write(output, rendered).map_err(|e| format!("write {output}: {e}"))?;
    // Quoting puts the entire module on one line. Restore statement
    // boundaries for line-sensitive lints and compiler diagnostics.
    let status = process::Command::new(rustfmt)
        .args([
            "--edition",
            "2024",
            "--config",
            "skip_children=true",
            output,
        ])
        .status()
        .map_err(|e| format!("run {} on {output}: {e}", rustfmt.display()))?;
    if !status.success() {
        return Err(format!("format {output}: {status}"));
    }
    Ok(())
}

struct FacadeSpec {
    layer_deps: BTreeMap<String, String>,
    reexports: Vec<String>,
    strip_mods: Vec<String>,
}

fn is_lint_attr(attr: &Attribute, name: &str) -> bool {
    let path = attr.path();
    if path.is_ident(name) {
        return true;
    }
    if path.is_ident("cfg_attr") {
        let Ok(list) = attr.meta.require_list() else {
            return false;
        };
        let Ok(args) = list.parse_args_with(
            syn::punctuated::Punctuated::<syn::Meta, syn::Token![,]>::parse_terminated,
        ) else {
            return false;
        };
        return args.iter().skip(1).any(|m| m.path().is_ident(name));
    }
    false
}

fn run_facade(input: &str, output: &str, spec: &FacadeSpec) -> Result<(), String> {
    let src = fs::read_to_string(input).map_err(|e| format!("read {input}: {e}"))?;
    let mut file = syn::parse_file(&src).map_err(|e| format!("parse {input}: {e}"))?;
    file.attrs.retain(|attr| !is_lint_attr(attr, "expect"));
    if !spec.strip_mods.is_empty() && !file.attrs.iter().any(|attr| is_lint_attr(attr, "allow")) {
        file.attrs
            .push(parse_quote!(#![allow(dead_code, unused_imports)]));
    }
    file.items.retain(|item| {
        let Item::Mod(m) = item else {
            return true;
        };
        !(m.content.is_none() && spec.strip_mods.iter().any(|s| m.ident == s))
    });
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

fn item_is_pub_crate(item: &Item) -> Option<&Ident> {
    match item {
        Item::Const(x) if is_pub_crate(&x.vis) => Some(&x.ident),
        Item::Enum(x) if is_pub_crate(&x.vis) => Some(&x.ident),
        Item::Fn(x) if is_pub_crate(&x.vis) => Some(&x.sig.ident),
        Item::Mod(x) if is_pub_crate(&x.vis) => Some(&x.ident),
        Item::Static(x) if is_pub_crate(&x.vis) => Some(&x.ident),
        Item::Struct(x) if is_pub_crate(&x.vis) => Some(&x.ident),
        Item::Trait(x) if is_pub_crate(&x.vis) => Some(&x.ident),
        Item::TraitAlias(x) if is_pub_crate(&x.vis) => Some(&x.ident),
        Item::Type(x) if is_pub_crate(&x.vis) => Some(&x.ident),
        Item::Union(x) if is_pub_crate(&x.vis) => Some(&x.ident),
        _ => None,
    }
}

fn is_boundary_file(path: &str) -> bool {
    let name = path.rsplit('/').next().unwrap_or(path);
    matches!(name, "mod.rs" | "lib.rs" | "main.rs")
}

fn run_check_visibility(output: &str, files: &[String]) -> Result<(), String> {
    let mut findings = Vec::new();
    for path in files {
        if is_boundary_file(path) {
            continue;
        }
        let src = fs::read_to_string(path).map_err(|e| format!("read {path}: {e}"))?;
        let parsed = syn::parse_file(&src).map_err(|e| format!("parse {path}: {e}"))?;
        for item in &parsed.items {
            if let Some(ident) = item_is_pub_crate(item) {
                findings.push(format!("{path}: pub(crate) {ident}"));
            } else if let Item::Use(u) = item
                && is_pub_crate(&u.vis)
            {
                findings.push(format!("{path}: pub(crate) use"));
            }
        }
    }
    let body = if findings.is_empty() {
        "ok\n".to_owned()
    } else {
        format!("{}\n", findings.join("\n"))
    };
    fs::write(output, body).map_err(|e| format!("write {output}: {e}"))
}

fn main() {
    let args: Vec<String> = env::args().skip(1).collect();
    if args.len() < 2 {
        eprintln!("usage: rust_layer_tool <promote-mod|facade|check-visibility> <args...>");
        process::exit(2);
    }
    let mode = args[0].as_str();

    let result = match mode {
        "promote-mod" if args.len() == 4 => run_promote_mod(&args[1], &args[2], args[3].as_ref()),
        "check-visibility" if args.len() >= 2 => run_check_visibility(&args[1], &args[2..]),
        "facade" if args.len() >= 3 => {
            let input = args[1].as_str();
            let output = args[2].as_str();
            let mut spec = FacadeSpec {
                layer_deps: BTreeMap::new(),
                reexports: Vec::new(),
                strip_mods: Vec::new(),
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
                    "--strip-mod" if i + 1 < args.len() => {
                        spec.strip_mods.push(args[i + 1].clone());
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
        other => Err(format!("unknown mode or missing arguments: {other}")),
    };

    if let Err(err) = result {
        eprintln!("rust_layer_tool: {err}");
        process::exit(1);
    }
}
