//! Refined entry signatures. Bodies use the same item parser and lowering as ordinary entries.
use crate::frontend::ast::FnItem;
use crate::ir::{
    Fold,
    requirement::{Domain, Requirement},
};
use proc_macro2::{Delimiter, TokenStream, TokenTree};
use quote::quote;
use std::collections::BTreeMap;
use std::num::NonZeroU64;
use syn::{Ident, LitInt, Token, braced, parenthesized, parse::ParseStream};

mod kw {
    syn::custom_keyword!(and);
    syn::custom_keyword!(abs_error);
}

/// Whether `s` starts a named numeric refinement alias:
/// `type Name = {v in Count | 0 <= v and v <= 255};`
pub(super) fn starts_type(s: ParseStream) -> syn::Result<bool> {
    s.call(syn::Attribute::parse_outer)?;
    s.parse::<syn::Visibility>()?;
    Ok(s.peek(Token![type]))
}

/// Parse `VIS? type Name = {v in (Count | Real) | ...};`.
pub(super) fn parse_type(s: ParseStream) -> syn::Result<crate::frontend::ast::RefinementItem> {
    let attrs = s.call(syn::Attribute::parse_outer)?;
    let vis: syn::Visibility = s.parse()?;
    s.parse::<Token![type]>()?;
    let name: Ident = s.parse()?;
    s.parse::<Token![=]>()?;
    let d;
    braced!(d in s);
    let dom = domain(&d)?;
    s.parse::<Token![;]>()?;
    Ok(crate::frontend::ast::RefinementItem {
        attrs,
        vis,
        name,
        domain: dom,
    })
}

pub(super) fn starts(s: ParseStream, refinements: &BTreeMap<String, Domain>) -> syn::Result<bool> {
    s.call(syn::Attribute::parse_outer)?;
    s.parse::<syn::Visibility>()?;
    if !s.peek(Token![fn]) {
        return Ok(false);
    }
    s.parse::<Token![fn]>()?;
    if !s.peek(Ident) {
        return Ok(false);
    }
    s.parse::<Ident>()?;
    if !s.peek(syn::token::Paren) {
        return Ok(false);
    }
    let args;
    parenthesized!(args in s);
    // A coordinate-only shader may have no host arguments. Only the
    // explicit contract distinguishes it from an ordinary named result.
    if args.is_empty() && s.peek(Token![->]) {
        s.parse::<Token![->]>()?;
        if !s.peek(Ident) {
            return Ok(false);
        }
        let result: Ident = s.parse()?;
        if result != "Real" && !refinements.contains_key(&result.to_string()) {
            return Ok(false);
        }
        return Ok(s.peek(Token![where]));
    }
    if s.peek(syn::token::Paren) {
        return Ok(true);
    }
    let tokens: Vec<TokenTree> = args.parse::<TokenStream>()?.into_iter().collect();
    if tokens
        .iter()
        .any(|t| matches!(t, TokenTree::Group(g) if g.delimiter() == Delimiter::Brace))
    {
        return Ok(true);
    }
    Ok(tokens.windows(2).any(|pair| {
        matches!(&pair[0], TokenTree::Punct(p) if p.as_char() == ':')
            && matches!(&pair[1], TokenTree::Ident(id) if refinements.contains_key(&id.to_string()))
    }))
}

pub(super) fn parse(s: ParseStream, refinements: &BTreeMap<String, Domain>) -> syn::Result<FnItem> {
    let attrs = s.call(syn::Attribute::parse_outer)?;
    let vis: syn::Visibility = s.parse()?;
    if matches!(vis, syn::Visibility::Inherited) {
        return Err(s.error("a requirement belongs to a visible entry"));
    }
    s.parse::<Token![fn]>()?;
    let name: Ident = s.parse()?;
    let mut params = Vec::new();
    let mut inputs = Vec::new();
    let mut group = || -> syn::Result<usize> {
        let args;
        parenthesized!(args in s);
        while !args.is_empty() {
            let arg: Ident = args.parse()?;
            args.parse::<Token![:]>()?;
            let (domain, ty) = if args.peek(syn::token::Brace) {
                let d;
                braced!(d in args);
                let dom = domain(&d)?;
                let ty = match dom {
                    Domain::Count(_) => quote!(usize),
                    Domain::Real(_) => quote!(f32),
                };
                (dom, ty)
            } else {
                let alias: Ident = args.parse()?;
                let dom = *refinements.get(&alias.to_string()).ok_or_else(|| {
                    syn::Error::new(alias.span(), format!("unknown refinement type `{alias}`"))
                })?;
                (dom, quote!(#alias))
            };
            params.push(quote!(#arg:#ty));
            inputs.push(domain);
            if args.is_empty() {
                break;
            }
            args.parse::<Token![,]>()?;
        }
        Ok(inputs.len())
    };
    let first = group()?;
    let curried = s.peek(syn::token::Paren);
    if curried && first == 0 {
        return Err(s.error("expected at least one specialization parameter"));
    }
    if curried {
        group()?;
    }
    s.parse::<Token![->]>()?;
    let result: Ident = s.parse()?;
    let output = if result == "Real" {
        None
    } else {
        Some(*refinements.get(&result.to_string()).ok_or_else(|| {
            syn::Error::new(
                result.span(),
                format!("unknown result refinement `{result}`"),
            )
        })?)
    };
    s.parse::<Token![where]>()?;
    s.parse::<kw::abs_error>()?;
    s.parse::<Token![<=]>()?;
    let numerator = natural(s)?;
    let denominator = if s.peek(Token![/]) {
        s.parse::<Token![/]>()?;
        natural(s)?
    } else {
        1
    };
    let denominator = NonZeroU64::new(denominator)
        .ok_or_else(|| s.error("abs_error denominator must be positive"))?;
    let body: syn::Block = s.parse()?;
    let mut entry = super::items::convert_fn(syn::parse2(quote! {
        #(#attrs)* #vis fn #name(#(#params),*) -> f32 #body
    })?)?;
    if output.is_some() {
        entry.ret = syn::parse_quote!(#result);
    }
    entry.requirement = Some(Requirement {
        output,
        inputs,
        scheduled: if curried { first } else { 0 },
        abs_error: (numerator, denominator),
    });
    Ok(entry)
}

fn natural(s: ParseStream) -> syn::Result<u64> {
    let n: LitInt = s.parse()?;
    if !n.suffix().is_empty() {
        return Err(syn::Error::new(n.span(), "expected an unsuffixed integer"));
    }
    n.base10_parse()
}

fn endpoint(s: ParseStream) -> syn::Result<i64> {
    let sign = if s.peek(Token![-]) {
        s.parse::<Token![-]>()?;
        -1
    } else {
        1
    };
    let x = natural(s)?;
    if x > Fold::EXACT_BOUND {
        return Err(s.error("endpoint exceeds the exact scalar range"));
    }
    Ok(sign * x as i64)
}

fn domain(s: ParseStream) -> syn::Result<Domain> {
    let binder: Ident = s.parse()?;
    s.parse::<Token![in]>()?;
    let ty: Ident = s.parse()?;
    let count = ty == "Count";
    if !count && ty != "Real" {
        return Err(syn::Error::new(ty.span(), "expected Count or Real"));
    }
    s.parse::<Token![|]>()?;
    let mut lo = count.then_some(0);
    let mut hi = count.then_some(Fold::EXACT_BOUND as i64);
    loop {
        let left = s.peek(Ident);
        let bound = if left { None } else { Some(endpoint(s)?) };
        let ident = |s: ParseStream| -> syn::Result<()> {
            let var: Ident = s.parse()?;
            if var != binder {
                return Err(syn::Error::new(
                    var.span(),
                    format!("expected the local domain binder `{binder}`"),
                ));
            }
            Ok(())
        };
        if left {
            ident(s)?;
        }
        let (less, strict) = if s.peek(Token![<=]) {
            s.parse::<Token![<=]>()?;
            (true, false)
        } else if s.peek(Token![>=]) {
            s.parse::<Token![>=]>()?;
            (false, false)
        } else if s.peek(Token![<]) {
            s.parse::<Token![<]>()?;
            (true, true)
        } else {
            s.parse::<Token![>]>()?;
            (false, true)
        };
        if strict && !count {
            return Err(s.error("use inclusive bounds for Real"));
        }
        let value = match bound {
            Some(x) => {
                ident(s)?;
                x
            }
            None => endpoint(s)?,
        };
        if left == less {
            hi = Some(hi.unwrap_or(i64::MAX).min(value - i64::from(strict)));
        } else {
            lo = Some(lo.unwrap_or(i64::MIN).max(value + i64::from(strict)));
        }
        if s.is_empty() {
            break;
        }
        s.parse::<kw::and>()?;
    }
    let (Some(lo), Some(hi)) = (lo, hi) else {
        return Err(s.error("Real requires both an upper and a lower bound"));
    };
    if lo > hi {
        return Err(s.error("empty input domain"));
    }
    Ok(if count {
        Domain::Count([lo as u32, hi as u32])
    } else {
        Domain::Real([lo as f32, hi as f32])
    })
}
