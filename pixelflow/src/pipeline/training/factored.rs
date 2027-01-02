//! # Expression parsing and serialization utilities for NNUE training.
//!
//! Provides parsers for two expression syntaxes:
//! - **S-expression**: `Add(Mul(Var(0), Var(1)), Var(2))` (test-only repro format)
//! - **Kernel code**: `(X * Y) + Z` (human-readable, round-trips with
//!   `parse_kernel_code_arena`/`arena_to_kernel_code`; the printer spells
//!   every op as a method, `((X).mul(Y)).add(Z)`, which the parser also takes)

use std::collections::HashMap;

use crate::ir::{ExprArena, ExprData, ExprId, Lit, Node, OpKind};

// ============================================================================
// Expression Parsing (for loading training data)
// ============================================================================

/// Parse an expression from a string representation.
///
/// Test-only helper for older logged repros in `OpName(child1, child2, ...)`
/// form such as `Add(Mul(Var(0), Var(1)), Var(2))`.
#[cfg(test)]
#[must_use]
pub fn parse_expr(s: &str) -> Option<(ExprArena, ExprId)> {
    let mut arena = ExprArena::new();
    let root = parse_expr_into(s, &mut arena)?;
    Some((arena, root))
}

/// Recursive S-expression parser that builds directly into an [`ExprArena`].
#[cfg(test)]
fn parse_expr_into(s: &str, arena: &mut ExprArena) -> Option<ExprId> {
    let s = s.trim();

    if let Some(inner) = s.strip_prefix("Var(").and_then(|r| r.strip_suffix(')')) {
        let idx: u8 = inner.trim().parse().ok()?;
        return Some(arena.push_var(idx));
    }
    if let Some(inner) = s.strip_prefix("Const(").and_then(|r| r.strip_suffix(')')) {
        let val: f32 = inner.trim().parse().ok()?;
        return Some(arena.push_const(val));
    }

    let paren_pos = s.find('(')?;
    let op_name = s[..paren_pos].to_lowercase();
    let inner = &s[paren_pos + 1..s.len() - 1];
    let children = split_args(inner);

    // `fract` and `hypot` are compound ops (no hardware instruction backs
    // them, see pixelflow-ir/src/kernel.rs), so they no longer have a single
    // OpKind to construct via push_unary/push_binary below. Build the same
    // primitive subgraph crate::ir::backend::compounds::Compounds does.
    match op_name.as_str() {
        "fract" if children.len() == 1 => {
            // fract(x) = x - floor(x)
            let a = parse_expr_into(children[0], arena)?;
            let floor_a = arena.push_unary(OpKind::Floor, a);
            return Some(arena.push_binary(OpKind::Sub, a, floor_a));
        }
        "hypot" if children.len() == 2 => {
            // hypot(x, y) = sqrt(x*x + y*y)
            let a = parse_expr_into(children[0], arena)?;
            let b = parse_expr_into(children[1], arena)?;
            let aa = arena.push_binary(OpKind::Mul, a, a);
            let bb = arena.push_binary(OpKind::Mul, b, b);
            let sum = arena.push_binary(OpKind::Add, aa, bb);
            return Some(arena.push_unary(OpKind::Sqrt, sum));
        }
        _ => {}
    }

    let op = parse_op_kind(&op_name)?;
    match (op.arity(), children.len()) {
        (1, 1) => {
            let a = parse_expr_into(children[0], arena)?;
            Some(arena.push_unary(op, a))
        }
        (2, 2) => {
            let a = parse_expr_into(children[0], arena)?;
            let b = parse_expr_into(children[1], arena)?;
            Some(arena.push_binary(op, a, b))
        }
        (3, 3) => {
            let a = parse_expr_into(children[0], arena)?;
            let b = parse_expr_into(children[1], arena)?;
            let c = parse_expr_into(children[2], arena)?;
            Some(arena.push_ternary(op, a, b, c))
        }
        _ => None,
    }
}

/// Parse operation name to OpKind.
#[cfg(test)]
fn parse_op_kind(name: &str) -> Option<OpKind> {
    match name.to_lowercase().as_str() {
        "add" => Some(OpKind::Add),
        "sub" => Some(OpKind::Sub),
        "mul" => Some(OpKind::Mul),
        "div" => Some(OpKind::Div),
        "neg" => Some(OpKind::Neg),
        "sqrt" => Some(OpKind::Sqrt),
        "rsqrt" => Some(OpKind::Rsqrt),
        "abs" => Some(OpKind::Abs),
        "min" => Some(OpKind::Min),
        "max" => Some(OpKind::Max),
        "muladd" | "mul_add" | "fma" => Some(OpKind::MulAdd),
        "recip" => Some(OpKind::Recip),
        "floor" => Some(OpKind::Floor),
        "ceil" => Some(OpKind::Ceil),
        "round" => Some(OpKind::Round),
        "sin" => Some(OpKind::Sin),
        "cos" => Some(OpKind::Cos),
        "tan" => Some(OpKind::Tan),
        "asin" => Some(OpKind::Asin),
        "acos" => Some(OpKind::Acos),
        "atan" => Some(OpKind::Atan),
        "atan2" => Some(OpKind::Atan2),
        "exp" => Some(OpKind::Exp),
        "exp2" => Some(OpKind::Exp2),
        "ln" => Some(OpKind::Ln),
        "log2" => Some(OpKind::Log2),
        "log10" => Some(OpKind::Log10),
        "pow" => Some(OpKind::Pow),
        _ => None,
    }
}

/// Split comma-separated arguments, respecting nested parentheses.
#[cfg(test)]
fn split_args(s: &str) -> Vec<&str> {
    let mut args = Vec::new();
    let mut depth = 0;
    let mut start = 0;

    for (i, c) in s.char_indices() {
        match c {
            '(' => depth += 1,
            ')' => depth -= 1,
            ',' if depth == 0 => {
                args.push(s[start..i].trim());
                start = i + 1;
            }
            _ => {}
        }
    }

    if start < s.len() {
        args.push(s[start..].trim());
    }

    args
}

// ============================================================================
// Kernel Code Parsing
// ============================================================================
//
// Grammar:
//   expr     ::= additive
//   additive ::= multiplicative (('+' | '-') multiplicative)*
//   mult     ::= postfix (('*' | '/') postfix)*
//   postfix  ::= primary ('.' method)*
//   method   ::= IDENT '(' expr? ')'
//   primary  ::= '(' expr ')' | '-' postfix | VAR | NUM
//   VAR      ::= 'X' | 'Y' | 'Z' | 'W'
//   NUM      ::= float literal

#[derive(Clone, Copy, PartialEq, Eq, Hash)]
enum NodeKey {
    Var(u8),
    Const(u32),
    Unary(OpKind, ExprId),
    Binary(OpKind, ExprId, ExprId),
    Ternary(OpKind, ExprId, ExprId, ExprId),
}

struct ArenaInterner {
    arena: ExprArena,
    nodes: HashMap<NodeKey, ExprId>,
}

impl ArenaInterner {
    fn new() -> Self {
        Self {
            arena: ExprArena::new(),
            nodes: HashMap::new(),
        }
    }

    fn push_key(&mut self, key: NodeKey) -> ExprId {
        if let Some(&existing) = self.nodes.get(&key) {
            return existing;
        }

        let id = match key {
            NodeKey::Var(i) => self.arena.push_var(i),
            NodeKey::Const(bits) => self.arena.push_const(f32::from_bits(bits)),
            NodeKey::Unary(op, a) => self.arena.push_unary(op, a),
            NodeKey::Binary(op, a, b) => self.arena.push_binary(op, a, b),
            NodeKey::Ternary(op, a, b, c) => self.arena.push_ternary(op, a, b, c),
        };
        self.nodes.insert(key, id);
        id
    }

    fn push_var(&mut self, index: u8) -> ExprId {
        self.push_key(NodeKey::Var(index))
    }

    fn push_const(&mut self, value: f32) -> ExprId {
        self.push_key(NodeKey::Const(value.to_bits()))
    }

    fn push_unary(&mut self, op: OpKind, a: ExprId) -> ExprId {
        self.push_key(NodeKey::Unary(op, a))
    }

    fn push_binary(&mut self, op: OpKind, a: ExprId, b: ExprId) -> ExprId {
        self.push_key(NodeKey::Binary(op, a, b))
    }

    fn push_ternary(&mut self, op: OpKind, a: ExprId, b: ExprId, c: ExprId) -> ExprId {
        self.push_key(NodeKey::Ternary(op, a, b, c))
    }

    fn finish(self, root: ExprId) -> (ExprArena, ExprId) {
        (self.arena, root)
    }
}

enum ParseOp {
    PrefixNeg,
    Binary(OpKind),
    GroupParen,
    GroupMethod { op: OpKind, commas: usize },
}

struct ArenaKernelParser<'a> {
    input: &'a str,
    pos: usize,
    interner: ArenaInterner,
}

impl<'a> ArenaKernelParser<'a> {
    fn new(input: &'a str) -> Self {
        Self {
            input,
            pos: 0,
            interner: ArenaInterner::new(),
        }
    }

    fn parse(mut self) -> Option<(ExprArena, ExprId)> {
        let root = self.parse_expr()?;
        self.skip_ws();
        (self.pos == self.input.len()).then(|| self.interner.finish(root))
    }

    fn parse_expr(&mut self) -> Option<ExprId> {
        let mut values = Vec::new();
        let mut ops = Vec::new();
        let mut expecting_operand = true;

        loop {
            self.skip_ws();

            if expecting_operand {
                match self.peek_char()? {
                    '(' => {
                        self.pos += 1;
                        ops.push(ParseOp::GroupParen);
                    }
                    '-' => {
                        self.pos += 1;
                        ops.push(ParseOp::PrefixNeg);
                    }
                    'W'..='Z' => {
                        let var = self.parse_variable_id()?;
                        values.push(self.interner.push_var(var));
                        expecting_operand = false;
                    }
                    c if c.is_ascii_digit() || c == '.' => {
                        let number = self.parse_number_literal()?;
                        values.push(self.interner.push_const(number));
                        expecting_operand = false;
                    }
                    _ => return None,
                }
                continue;
            }

            if self.consume_char('.') {
                let method = self.parse_ident_at_pos()?;
                self.skip_ws();
                if !self.consume_char('(') {
                    return None;
                }

                let op = OpKind::from_name(method)?;
                if op.arity() == 1 {
                    self.skip_ws();
                    if !self.consume_char(')') {
                        return None;
                    }
                    let base = values.pop()?;
                    values.push(self.interner.push_unary(op, base));
                } else {
                    ops.push(ParseOp::GroupMethod { op, commas: 0 });
                    expecting_operand = true;
                }
                continue;
            }

            Self::reduce_prefix_negs(&mut self.interner, &mut values, &mut ops)?;
            self.skip_ws();

            match self.peek_char() {
                Some('+') | Some('-') | Some('*') | Some('/') => {
                    let op = self.parse_binary_op()?;
                    Self::reduce_binary_ops(&mut self.interner, &mut values, &mut ops, op)?;
                    ops.push(ParseOp::Binary(op));
                    expecting_operand = true;
                }
                Some(',') => {
                    self.pos += 1;
                    Self::reduce_until_group(&mut self.interner, &mut values, &mut ops)?;
                    match ops.last_mut() {
                        Some(ParseOp::GroupMethod { commas, .. }) => {
                            *commas += 1;
                            expecting_operand = true;
                        }
                        _ => return None,
                    }
                }
                Some(')') => {
                    self.pos += 1;
                    Self::reduce_until_group(&mut self.interner, &mut values, &mut ops)?;
                    match ops.pop()? {
                        ParseOp::GroupParen => {}
                        ParseOp::GroupMethod { op, commas } => {
                            let explicit_args = commas + 1;
                            if explicit_args + 1 != op.arity() {
                                return None;
                            }
                            let value = match op.arity() {
                                2 => {
                                    let b = values.pop()?;
                                    let a = values.pop()?;
                                    self.interner.push_binary(op, a, b)
                                }
                                3 => {
                                    let c = values.pop()?;
                                    let b = values.pop()?;
                                    let a = values.pop()?;
                                    self.interner.push_ternary(op, a, b, c)
                                }
                                _ => return None,
                            };
                            values.push(value);
                        }
                        ParseOp::PrefixNeg | ParseOp::Binary(_) => return None,
                    }
                }
                None => {
                    Self::reduce_until_group(&mut self.interner, &mut values, &mut ops)?;
                    if !ops.is_empty() {
                        return None;
                    }
                    return (values.len() == 1).then(|| values.pop()).flatten();
                }
                _ => return None,
            }
        }
    }

    fn reduce_prefix_negs(
        interner: &mut ArenaInterner,
        values: &mut Vec<ExprId>,
        ops: &mut Vec<ParseOp>,
    ) -> Option<()> {
        while matches!(ops.last(), Some(ParseOp::PrefixNeg)) {
            ops.pop();
            let value = values.pop()?;
            values.push(interner.push_unary(OpKind::Neg, value));
        }
        Some(())
    }

    fn reduce_binary_ops(
        interner: &mut ArenaInterner,
        values: &mut Vec<ExprId>,
        ops: &mut Vec<ParseOp>,
        incoming: OpKind,
    ) -> Option<()> {
        loop {
            match ops.last() {
                Some(ParseOp::Binary(current))
                    if Self::precedence(*current) >= Self::precedence(incoming) =>
                {
                    let current = match ops.pop()? {
                        ParseOp::Binary(op) => op,
                        _ => unreachable!(),
                    };
                    let b = values.pop()?;
                    let a = values.pop()?;
                    values.push(interner.push_binary(current, a, b));
                }
                Some(ParseOp::PrefixNeg) => {
                    Self::reduce_prefix_negs(interner, values, ops)?;
                }
                _ => break,
            }
        }
        Some(())
    }

    fn reduce_until_group(
        interner: &mut ArenaInterner,
        values: &mut Vec<ExprId>,
        ops: &mut Vec<ParseOp>,
    ) -> Option<()> {
        loop {
            match ops.last() {
                Some(ParseOp::Binary(_)) => {
                    let op = match ops.pop()? {
                        ParseOp::Binary(op) => op,
                        _ => unreachable!(),
                    };
                    let b = values.pop()?;
                    let a = values.pop()?;
                    values.push(interner.push_binary(op, a, b));
                }
                Some(ParseOp::PrefixNeg) => {
                    Self::reduce_prefix_negs(interner, values, ops)?;
                }
                _ => break,
            }
        }
        Some(())
    }

    fn precedence(op: OpKind) -> u8 {
        match op {
            OpKind::Add | OpKind::Sub => 1,
            OpKind::Mul | OpKind::Div => 2,
            _ => 0,
        }
    }

    fn skip_ws(&mut self) {
        while matches!(self.peek_char(), Some(c) if c.is_whitespace()) {
            self.pos += 1;
        }
    }

    fn peek_char(&self) -> Option<char> {
        self.input[self.pos..].chars().next()
    }

    fn consume_char(&mut self, expected: char) -> bool {
        if self.peek_char() == Some(expected) {
            self.pos += expected.len_utf8();
            true
        } else {
            false
        }
    }

    fn parse_variable_id(&mut self) -> Option<u8> {
        let var = match self.peek_char()? {
            'X' => 0,
            'Y' => 1,
            'Z' => 2,
            'W' => 3,
            _ => return None,
        };
        self.pos += 1;
        Some(var)
    }

    fn parse_number_literal(&mut self) -> Option<f32> {
        let start = self.pos;
        let mut seen_digit = false;
        let mut seen_dot = false;
        let mut seen_exp = false;

        while let Some(c) = self.peek_char() {
            match c {
                '0'..='9' => {
                    seen_digit = true;
                    self.pos += 1;
                }
                '.' if !seen_dot && !seen_exp => {
                    seen_dot = true;
                    self.pos += 1;
                }
                'e' | 'E' if seen_digit && !seen_exp => {
                    seen_exp = true;
                    self.pos += 1;
                    if matches!(self.peek_char(), Some('+') | Some('-')) {
                        self.pos += 1;
                    }
                }
                _ => break,
            }
        }

        (self.pos > start && seen_digit)
            .then(|| self.input[start..self.pos].parse().ok())
            .flatten()
    }

    fn parse_ident_at_pos(&mut self) -> Option<&'a str> {
        let start = self.pos;
        let (ident, _) = parse_ident(&self.input[start..])?;
        self.pos += ident.len();
        Some(ident)
    }

    fn parse_binary_op(&mut self) -> Option<OpKind> {
        let op = match self.peek_char()? {
            '+' => OpKind::Add,
            '-' => OpKind::Sub,
            '*' => OpKind::Mul,
            '/' => OpKind::Div,
            _ => return None,
        };
        self.pos += 1;
        Some(op)
    }
}

/// Parser result: (parsed value, remaining input)
///
/// Parse kernel code directly into an [`ExprArena`] (DAG) with structural sharing.
///
/// Identical subexpressions map to the same [`ExprId`], so the returned arena is
/// a true DAG rather than a duplicated tree.  The dedup key is node equality:
/// two nodes are shared iff they have the same [`OpKind`] and the same child
/// [`ExprId`]s (or the same leaf value).
///
/// Returns `None` if the input fails to parse.
#[must_use]
pub fn parse_kernel_code_arena(s: &str) -> Option<(ExprArena, ExprId)> {
    ArenaKernelParser::new(s.trim()).parse()
}

/// Parse an identifier (method name). Accepts `[a-zA-Z_][a-zA-Z0-9_]*`
/// to handle op names with digits like `atan2`, `exp2`, `log2`, `log10`.
fn parse_ident(input: &str) -> Option<(&str, &str)> {
    let mut chars = input.char_indices();
    // First character must be alphabetic or underscore
    match chars.next() {
        Some((_, c)) if c.is_ascii_alphabetic() || c == '_' => {}
        _ => return None,
    }
    // Remaining characters can also include digits
    let end = chars
        .find(|(_, c)| !c.is_ascii_alphanumeric() && *c != '_')
        .map(|(i, _)| i)
        .unwrap_or(input.len());

    Some((&input[..end], &input[end..]))
}

// ============================================================================
// Arena → Kernel Code Serialization
// ============================================================================

/// Convert an [`ExprArena`] subtree into kernel code syntax.
#[must_use]
pub fn arena_to_kernel_code(arena: &ExprArena, root: ExprId) -> String {
    enum Task<'a> {
        Visit(Node<'a, ExprData>),
        Emit {
            node: Node<'a, ExprData>,
            arity: usize,
        },
    }

    let mut stack = vec![Task::Visit(arena.at(root))];
    let mut result_stack: Vec<String> = Vec::new();

    while let Some(task) = stack.pop() {
        match task {
            Task::Visit(node) => {
                let arity = node.child_count();
                stack.push(Task::Emit { node, arity });
                let children: Vec<_> = node.children().collect();
                for child in children.into_iter().rev() {
                    stack.push(Task::Visit(child));
                }
            }
            Task::Emit { node, arity } => {
                let start = result_stack.len().saturating_sub(arity);
                let args: Vec<String> = result_stack.drain(start..).collect();
                let emitted = match (node.get(), node.child_count()) {
                    (ExprData::Placeholder(identity), _) => panic!(
                        "arena_to_kernel_code: fold index scope {identity} escaped without its binder"
                    ),
                    (ExprData::Var(0), _) => "X".into(),
                    (ExprData::Var(1), _) => "Y".into(),
                    (ExprData::Var(2), _) => "Z".into(),
                    (ExprData::Var(3), _) => "W".into(),
                    (ExprData::Var(i), _) => panic!(
                        "arena_to_kernel_code: variable index {} exceeds X/Y/Z/W range",
                        i
                    ),
                    (ExprData::Const(Lit::Real(v)), _) => format_const_kc(*v),
                    (ExprData::Const(m @ (Lit::Mask(_) | Lit::Int(_))), _) => {
                        panic!("arena_to_kernel_code: the literal {m} has no `kernel!` spelling")
                    }
                    (ExprData::Param(i), _) => panic!(
                        "ExprData::Param({}) reached arena_to_kernel_code: a `Param` has no value",
                        i
                    ),
                    (ExprData::Buffer(b), _) => panic!(
                        "ExprData::Buffer({}) reached arena_to_kernel_code — memory ops require \
                         a binding table, not yet wired (M2, see KERNELS_AND_LATTICES.md)",
                        b.0
                    ),
                    (ExprData::Uniform(u), _) => panic!(
                        "ExprData::Uniform({}) reached arena_to_kernel_code — kernel code has \
                         no block to read it from",
                        u.0
                    ),
                    (ExprData::Precision(_), _) => {
                        panic!("extract precision before exporting an exact corpus expression")
                    }
                    (ExprData::Ref(k) | ExprData::Apply(k), _) => panic!(
                        "ExprData::Ref({k:?}) reached arena_to_kernel_code — kernel code has \
                         no syntax for a reference; expand_refs first"
                    ),
                    (ExprData::Fold(_), _) => panic!(
                        "a bounded fold reached arena_to_kernel_code — kernel code has no \
                         syntax for a binder"
                    ),
                    (ExprData::Op(op), 1..=3) => emit_op_kc(*op, &args),
                    (ExprData::Op(op), _) => panic!(
                        "arena_to_kernel_code: Nary({}) not representable in kernel code syntax",
                        op.name()
                    ),
                };
                result_stack.push(emitted);
            }
        }
    }

    result_stack
        .pop()
        .unwrap_or_else(|| panic!("arena_to_kernel_code: empty result stack"))
}

/// Emit an operation in kernel code syntax: a method on its first operand,
/// spelled by [`OpKind::name`]. The parser resolves a method through
/// [`OpKind::from_name`], so every op this prints parses back to itself —
/// `+`, `-`, `*`, `/` and prefix `-` included, as `.add(..)` and `.neg()`.
fn emit_op_kc(op: OpKind, args: &[String]) -> String {
    let (receiver, rest) = args
        .split_first()
        .unwrap_or_else(|| panic!("emit_op_kc: {} has no operand to call it on", op.name()));
    format!("({receiver}).{}({})", op.name(), rest.join(", "))
}

/// Format a constant for kernel code syntax.
fn format_const_kc(v: f32) -> String {
    if !v.is_finite() {
        panic!("arena_to_kernel_code: non-finite constant {v} cannot be represented");
    }
    if v.is_sign_negative() && v != 0.0 {
        return format!("(-{})", format_const_kc(-v));
    }
    // Rust's Display for f32 produces the shortest round-trip representation.
    format!("{v}")
}

// ============================================================================
// Tests
// ============================================================================

#[cfg(test)]
mod tests {
    use super::*;

    /// The values the frozen corpus expressions' third and fourth variables
    /// take. Those were the Z and W coordinates; a lattice has two axes now,
    /// so the fixtures' `Var(2)`/`Var(3)` are bound as arguments — invariant
    /// across the lattice, which at a single point is the same number the
    /// coordinate carried.
    const REWRITE_BUG_ARGS: [f32; 2] = [1.3, -0.2];

    /// Replace the frozen fixtures' `Var(2)`/`Var(3)` with the values they
    /// used to carry as the Z and W coordinates.
    ///
    /// **Every** consumer of a fixture goes through this, which is the whole
    /// point. A scalar oracle used to substitute here while the JIT harness
    /// fed the emitter zeros in those lanes, so the two evaluated different
    /// programs and disagreed by three orders of magnitude — a silent numeric
    /// divergence, not a failure. `emit::compile` now refuses an arena that
    /// names a retired axis, so a fixture that skipped this panics rather
    /// than diverging, which is why that pairing is no longer what defends
    /// the invariant.
    ///
    /// Constants, not uniforms: the collapse ABI is called with a null
    /// context in these harnesses, so a uniform read would fault. A constant
    /// needs no context and denotes exactly the same number either way.
    fn bind_retired_axes(arena: &ExprArena, id: ExprId) -> (ExprArena, ExprId) {
        let mut arena = arena.clone();
        let subs: Vec<(u8, ExprId)> = REWRITE_BUG_ARGS
            .iter()
            .enumerate()
            .map(|(i, &v)| {
                let axis = crate::ir::arena::COORD_AXES as u8 + i as u8;
                (axis, arena.push_const(v))
            })
            .collect();
        let id = arena.substitute_vars_with(id, &subs);
        // The precondition `emit::compile` will assert, checked here where
        // *every* caller reaches it on *every* architecture. This file used
        // to reach the emitter only from `cfg(target_arch = "aarch64")`
        // comparisons, so on an x86 machine these arenas never met it at all
        // — and it learned that from a macOS runner twice. Asserting the
        // precondition rather than the outcome is what makes the next miss
        // local.
        assert_eq!(
            arena.retired_axis(id),
            None,
            "bind_retired_axes left a reachable retired axis"
        );
        (arena, id)
    }

    /// `substitute_vars_with` rewrites the reachable graph and leaves what it
    /// replaced behind, so the arena still *holds* `Var(2)` afterwards. What
    /// matters — and what the emitter asks — is whether one is reachable from
    /// the root. Scanning every node instead cost this change a CI round trip.
    #[test]
    fn substitution_clears_the_reachable_retired_axes_not_the_arena() {
        let mut a = ExprArena::new();
        let y = a.push_var(1);
        let z = a.push_var(2);
        let w = a.push_var(3);
        let zw = a.push_binary(crate::ir::OpKind::Add, z, w);
        let root = a.push_binary(crate::ir::OpKind::Mul, y, zw);
        assert!(
            a.retired_axis(root).is_some_and(|v| v == 2 || v == 3),
            "the fixture names a retired axis (which one depends on walk order)"
        );

        let (bound, bound_root) = bind_retired_axes(&a, root);
        assert_eq!(
            bound.retired_axis(bound_root),
            None,
            "nothing reachable names a retired axis after substitution"
        );
        assert!(
            bound.len() > a.len(),
            "the replaced nodes are still in the arena, merely unreachable"
        );
    }

    #[test]
    fn parse_kernel_code_arena_basic() {
        // Simple expression: no structural sharing expected.
        let (arena, root) = parse_kernel_code_arena("(X + Y)").unwrap();
        assert!(
            arena.len() >= 3,
            "expected at least 3 nodes (X, Y, Add); got {}",
            arena.len()
        );
        let _ = root; // root is valid
    }

    #[test]
    fn parse_kernel_code_arena_structural_sharing() {
        // (X + X): the two X leaves are structurally identical and should share an id.
        let (arena, _root) = parse_kernel_code_arena("(X + X)").unwrap();
        // Without sharing: 3 nodes (X, X, Add). With sharing: 2 nodes (X, Add).
        assert_eq!(
            arena.len(),
            2,
            "expected 2 unique nodes for (X + X) with sharing, got {}",
            arena.len()
        );
    }

    #[test]
    fn parse_kernel_code_arena_deeply_shared() {
        // ((X + Y) * (X + Y)): the (X + Y) subtree appears twice — should be shared.
        // Without sharing: 7 nodes. With sharing: 4 nodes (X, Y, Add, Mul).
        let (arena, _root) = parse_kernel_code_arena("((X + Y) * (X + Y))").unwrap();
        assert_eq!(
            arena.len(),
            4,
            "expected 4 unique nodes for ((X+Y)*(X+Y)) with sharing, got {}",
            arena.len()
        );
    }

    #[test]
    fn parse_kernel_code_arena_round_trip() {
        // Arena parse + arena_to_kernel_code should re-parse cleanly.
        let src = "((X * Y) + (X * Y))";
        let (arena, root) = parse_kernel_code_arena(src).unwrap();
        let code = arena_to_kernel_code(&arena, root);
        assert!(
            parse_kernel_code_arena(&code).is_some(),
            "arena round-trip produced un-parseable code: {code}"
        );
    }

    #[test]
    fn parse_kernel_code_arena_methods() {
        let src = "(((X).abs()).min(Y)).mul_add(Z, W)";
        let (arena, root) = parse_kernel_code_arena(src).unwrap();
        let code = arena_to_kernel_code(&arena, root);
        let (reparsed, reparsed_root) = parse_kernel_code_arena(&code).unwrap();
        assert_eq!(code, arena_to_kernel_code(&reparsed, reparsed_root));
        assert!(
            arena.len() >= 7,
            "expected method-heavy parse to build a real DAG"
        );
    }

    /// The printer spells an op by [`OpKind::name`] and the parser resolves a
    /// method by [`OpKind::from_name`], so every op with operands must print
    /// to text that parses back to that op over the same operands — the four
    /// arithmetic operators and prefix `-` included, which print as methods.
    #[test]
    fn every_op_prints_as_a_method_that_parses_back_to_itself() {
        const OPERAND_AXES: [u8; 3] = [0, 1, 2];
        for op in OpKind::all().filter(|op| {
            (1..=OPERAND_AXES.len()).contains(&op.arity())
                && !matches!(
                    op.signature(),
                    crate::ir::Signature::Fold
                        | crate::ir::Signature::Tuple
                        | crate::ir::Signature::Leaf
                )
                && !matches!(
                    op.signature(),
                    crate::ir::Signature::Fixed { params, .. }
                        if params.contains(&crate::ir::Sort::Buffer)
                )
        }) {
            let axes = &OPERAND_AXES[..op.arity()];
            let mut arena = ExprArena::new();
            let operands: Vec<ExprId> = axes
                .iter()
                .enumerate()
                .map(|(pos, &i)| {
                    let v = arena.push_var(i);
                    match op.signature() {
                        crate::ir::Signature::Fixed { params, .. } => match params[pos] {
                            crate::ir::Sort::Real => v,
                            crate::ir::Sort::Int => arena.push_unary(OpKind::Bits, v),
                            crate::ir::Sort::Mask => arena.push_binary(OpKind::Lt, v, v),
                            crate::ir::Sort::Buffer | crate::ir::Sort::Tuple => {
                                unreachable!("no fixed-arity op takes a buffer or tuple")
                            }
                        },
                        crate::ir::Signature::Choice => {
                            if pos == 0 {
                                arena.push_binary(OpKind::Lt, v, v)
                            } else {
                                v
                            }
                        }
                        crate::ir::Signature::Bitwise => arena.push_unary(OpKind::Bits, v),
                        crate::ir::Signature::Derivative
                        | crate::ir::Signature::Tuple
                        | crate::ir::Signature::Leaf
                        | crate::ir::Signature::Fold => v,
                    }
                })
                .collect();
            let root = match operands[..] {
                [a] => arena.push_unary(op, a),
                [a, b] => arena.push_binary(op, a, b),
                [a, b, c] => arena.push_ternary(op, a, b, c),
                _ => panic!("{op:?}: arity {} was filtered out", op.arity()),
            };

            let code = arena_to_kernel_code(&arena, root);
            let (reparsed, reparsed_root) = parse_kernel_code_arena(&code)
                .unwrap_or_else(|| panic!("{op:?} printed as {code:?}, which does not parse"));

            let reparsed_root = reparsed.at(reparsed_root);
            assert_eq!(reparsed_root.kind(), op, "{code:?}");
            let children: Vec<ExprData> =
                reparsed_root.children().map(|c| c.get().clone()).collect();
            let expected: Vec<ExprData> = operands
                .iter()
                .map(|&id| arena.at(id).get().clone())
                .collect();
            assert_eq!(children, expected, "{code:?}");
        }
    }

    // ========================================================================
    // Kernel Code Parser Tests
    // ========================================================================

    // ================================================================
    // expr_to_kernel_code round-trip tests
    // ================================================================
}
