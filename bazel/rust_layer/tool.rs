use proc_macro2::Span;
use quote::quote;
use std::collections::BTreeMap;
use std::env;
use std::fs;
use std::ops::Range;
use std::process;
use syn::{Attribute, Field, Ident, ImplItem, Item, Visibility, parse_quote};

fn is_pub_crate(vis: &Visibility) -> bool {
    match vis {
        Visibility::Restricted(r) => r.path.is_ident("crate"),
        _ => false,
    }
}

/// Byte ranges of the `pub(crate)` visibilities that promotion rewrites.
#[derive(Default)]
struct Promotions(Vec<Range<usize>>);

impl Promotions {
    fn vis(&mut self, vis: &Visibility) {
        let Visibility::Restricted(r) = vis else {
            return;
        };
        if !r.path.is_ident("crate") {
            return;
        }
        let start = r.pub_token.span.byte_range().start;
        let end = r.paren_token.span.close().byte_range().end;
        self.0.push(start..end);
    }

    fn fields<'a>(&mut self, fields: impl IntoIterator<Item = &'a Field>) {
        for field in fields {
            self.vis(&field.vis);
        }
    }

    fn item(&mut self, item: &Item) {
        match item {
            Item::Const(x) => self.vis(&x.vis),
            Item::Enum(x) => self.vis(&x.vis),
            Item::Fn(x) => self.vis(&x.vis),
            Item::Impl(x) => {
                for impl_item in &x.items {
                    match impl_item {
                        ImplItem::Const(c) => self.vis(&c.vis),
                        ImplItem::Fn(f) => self.vis(&f.vis),
                        ImplItem::Type(t) => self.vis(&t.vis),
                        _ => {}
                    }
                }
            }
            Item::Mod(x) => self.vis(&x.vis),
            Item::Static(x) => self.vis(&x.vis),
            Item::Struct(x) => {
                self.vis(&x.vis);
                self.fields(&x.fields);
            }
            Item::Trait(x) => self.vis(&x.vis),
            Item::TraitAlias(x) => self.vis(&x.vis),
            Item::Type(x) => self.vis(&x.vis),
            Item::Union(x) => {
                self.vis(&x.vis);
                self.fields(&x.fields.named);
            }
            Item::Use(x) => self.vis(&x.vis),
            _ => {}
        }
    }
}

/// Promote visibilities by editing the source text in place, so that every
/// other byte survives and a diagnostic in the generated file names the same
/// line as the file it came from.
fn promote(src: &str) -> Result<String, String> {
    let file = syn::parse_file(src).map_err(|e| format!("parse: {e}"))?;
    // `parse_file` strips these before it assigns offsets.
    if file.shebang.is_some() || src.starts_with('\u{feff}') {
        return Err("a shebang or byte-order mark would shift every span".to_owned());
    }
    let mut promotions = Promotions::default();
    for item in &file.items {
        promotions.item(item);
    }
    let mut out = src.to_owned();
    // Back to front, so the ranges still to be applied stay valid.
    for range in promotions.0.into_iter().rev() {
        let found = src.get(range.clone());
        if !found.is_some_and(|text| text.starts_with("pub") && text.ends_with(')')) {
            return Err(format!(
                "span {range:?} is not a `pub(crate)` (is proc-macro2's `span-locations` enabled?)"
            ));
        }
        out.replace_range(range, "#[doc(hidden)] pub");
    }
    Ok(out)
}

fn run_promote_mod(input: &str, output: &str) -> Result<(), String> {
    let src = fs::read_to_string(input).map_err(|e| format!("read {input}: {e}"))?;
    let promoted = promote(&src).map_err(|e| format!("promote {input}: {e}"))?;
    fs::write(output, promoted).map_err(|e| format!("write {output}: {e}"))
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
        "promote-mod" if args.len() >= 3 => run_promote_mod(&args[1], &args[2]),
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
