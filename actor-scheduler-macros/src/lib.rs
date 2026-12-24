//! Proc macros for actor-scheduler troupe system.
//!
//! This crate provides two macros:
//! - `troupe!` - Generates a Troupe struct with Directory, ExposedHandles, and lifecycle methods
//! - `ports!` - Generates an actor's output word and its wiring

use proc_macro::{Delimiter, TokenStream, TokenTree};

/// Actor attributes parsed from bracket syntax
#[derive(Default)]
struct ActorAttrs {
    is_main: bool,
    is_exposed: bool,
    is_waker: bool,
}

/// Parse attributes from a bracket group like [main], [expose], [main, expose]
fn parse_attrs(group_str: &str) -> ActorAttrs {
    let mut attrs = ActorAttrs::default();
    for part in group_str.split(',') {
        match part.trim() {
            "main" => attrs.is_main = true,
            "expose" => attrs.is_exposed = true,
            // An actor that blocks in `handle_os()` on a file descriptor (epoll,
            // kqueue) needs a `WakeHandler` wired into its inbound handles so
            // sends interrupt the poll. `[waker]` reserves a slot in the
            // generated `Wakers` struct for that actor. `[main]` implies a
            // waker slot too (the platform waker), preserving prior behavior.
            "waker" => attrs.is_waker = true,
            "" => {}
            other => panic!("unknown attribute: {}", other),
        }
    }
    attrs
}

/// SPSC buffer capacity for each generated actor's inbound channels.
const TROUPE_DEFAULT_BUFFER_SIZE: usize = 1024;

/// One declared actor: name, type, and the [attrs] that shape its wiring.
struct ActorSpec {
    name: String,
    ty: String,
    is_main: bool,
    is_exposed: bool,
    /// True for [main] or [waker] — reserves a slot in the generated `Wakers` struct.
    is_waker_slot: bool,
}

/// Generates a Troupe struct with Directory, ExposedHandles, and lifecycle methods.
///
/// # Syntax
///
/// ```text
/// troupe! {
///     actor_name: ActorType,
///     actor_name: ActorType [main],      // runs on calling thread
///     actor_name: ActorType [expose],    // handle exposed to parent
///     actor_name: ActorType [main, expose], // both
/// }
/// ```
///
/// This generates:
/// - `pub struct Directory { ... }` - all actor handles
/// - `pub struct ExposedHandles { ... }` - only [expose] handles
/// - `pub struct Troupe { ... }` - owns schedulers
/// - `impl Troupe`:
///   - `pub fn new() -> Self` - creates channels, builds directory
///   - `pub fn exposed(&mut self) -> ExposedHandles` - registers new producers
///   - `launch(self, workers)` - starts workers and returns the main scheduler and actor
///   - `pub fn play(self) -> Result<()>` - runs scoped threads
/// - `pub fn run() -> Result<()>` - convenience function (new + play)
#[proc_macro]
pub fn troupe(input: TokenStream) -> TokenStream {
    // Parse: name: Type [attrs], ...
    let mut actors: Vec<ActorSpec> = Vec::new();
    let mut tokens = input.into_iter().peekable();

    while let Some(tok) = tokens.next() {
        // Expect: name (identifier)
        let name = match tok {
            TokenTree::Ident(id) => id.to_string(),
            TokenTree::Punct(_) => continue, // skip commas
            _ => continue,
        };

        // Expect: :
        match tokens.next() {
            Some(TokenTree::Punct(p)) if p.as_char() == ':' => {}
            _ => panic!("expected `:` after actor name '{}'", name),
        }

        // Expect: Type (may include generics like Actor<T> or Actor<'a>)
        // Collect all tokens until we hit [attrs], comma, or EOL
        let mut type_tokens = Vec::new();
        loop {
            match tokens.peek() {
                Some(TokenTree::Punct(p)) if p.as_char() == ',' => break,
                Some(TokenTree::Group(g)) if g.delimiter() == Delimiter::Bracket => break,
                None => break,
                Some(_) => {}
            }
            if let Some(tok) = tokens.next() {
                type_tokens.push(tok);
            }
        }

        let type_name = type_tokens
            .into_iter()
            .map(|t| t.to_string())
            .collect::<Vec<_>>()
            .join("");

        if type_name.is_empty() {
            panic!("expected type after colon for actor '{}'", name);
        }

        // Check for [attrs]
        let mut attrs = ActorAttrs::default();
        if let Some(TokenTree::Group(g)) = tokens.peek()
            && g.delimiter() == Delimiter::Bracket
        {
            let inner = g.stream().to_string();
            attrs = parse_attrs(&inner);
            tokens.next(); // consume the bracket group
        }

        actors.push(ActorSpec {
            name,
            ty: type_name,
            is_main: attrs.is_main,
            is_exposed: attrs.is_exposed,
            is_waker_slot: attrs.is_main || attrs.is_waker,
        });

        // Skip comma if present
        if let Some(TokenTree::Punct(p)) = tokens.peek()
            && p.as_char() == ','
        {
            tokens.next();
        }
    }

    // Validate exactly one main
    let main_count = actors.iter().filter(|a| a.is_main).count();
    if main_count != 1 {
        panic!(
            "exactly one actor must be marked [main], found {}",
            main_count
        );
    }

    // Generate Directory fields (all actors)
    let dir_fields: String = actors
        .iter()
        .map(|a| {
            let (name, ty) = (&a.name, &a.ty);
            format!(
                "pub {name}: ::actor_scheduler::ActorHandle<
                    <{ty} as ::actor_scheduler::ActorTypes>::Data,
                    <{ty} as ::actor_scheduler::ActorTypes>::Control,
                    <{ty} as ::actor_scheduler::ActorTypes>::Management,
                >,"
            )
        })
        .collect::<Vec<_>>()
        .join("\n");

    // Generate ExposedHandles fields (only exposed actors)
    let exposed_actors: Vec<_> = actors.iter().filter(|a| a.is_exposed).collect();
    let exposed_fields: String = exposed_actors
        .iter()
        .map(|a| {
            let (name, ty) = (&a.name, &a.ty);
            format!(
                "pub {name}: ::actor_scheduler::ActorHandle<
                    <{ty} as ::actor_scheduler::ActorTypes>::Data,
                    <{ty} as ::actor_scheduler::ActorTypes>::Control,
                    <{ty} as ::actor_scheduler::ActorTypes>::Management,
                >,"
            )
        })
        .collect::<Vec<_>>()
        .join("\n");

    // Generate exposed() impl - creates new SPSC handles from builders
    let exposed_add_producer: String = exposed_actors
        .iter()
        .map(|a| format!("{name}: self.{name}_builder.add_producer(),", name = a.name))
        .collect::<Vec<_>>()
        .join("\n");

    // Generate builder fields for Troupe struct (builders, not schedulers)
    let builder_fields: String = actors
        .iter()
        .map(|a| {
            let (name, ty) = (&a.name, &a.ty);
            format!(
                "{name}_builder: ::actor_scheduler::ActorBuilder<
                    <{ty} as ::actor_scheduler::ActorTypes>::Data,
                    <{ty} as ::actor_scheduler::ActorTypes>::Control,
                    <{ty} as ::actor_scheduler::ActorTypes>::Management,
                >,"
            )
        })
        .collect::<Vec<_>>()
        .join("\n");

    // Generate per-actor directory fields in Troupe
    let dir_storage_fields: String = actors
        .iter()
        .map(|a| format!("{}_dir: Directory,", a.name))
        .collect::<Vec<_>>()
        .join("\n");

    // Generate builder creation in new_with_wakers().
    // Waker-slot actors ([main] or [waker]) take their `wakers.<name>` field;
    // all others get None.
    let create_builders: String = actors
        .iter()
        .map(|a| {
            let (name, ty) = (&a.name, &a.ty);
            let waker = if a.is_waker_slot {
                format!("wakers.{name}")
            } else {
                "None".to_string()
            };
            format!(
                "let mut {name}_builder = ::actor_scheduler::ActorBuilder::<
                    <{ty} as ::actor_scheduler::ActorTypes>::Data,
                    <{ty} as ::actor_scheduler::ActorTypes>::Control,
                    <{ty} as ::actor_scheduler::ActorTypes>::Management,
                >::new({TROUPE_DEFAULT_BUFFER_SIZE}, {waker});"
            )
        })
        .collect::<Vec<_>>()
        .join("\n");

    // `Wakers` struct: one optional handle per waker slot. Always has at least
    // the [main] actor's field, so `new_with_waker`/`new` shims below compile.
    let wakers_fields: String = actors
        .iter()
        .filter(|a| a.is_waker_slot)
        .map(|a| {
            format!(
                "pub {}: ::std::option::Option<::std::sync::Arc<dyn ::actor_scheduler::WakeHandler>>,",
                a.name
            )
        })
        .collect::<Vec<_>>()
        .join("\n");

    // `Wakers { main: main_waker, <other slots>: None }` for the back-compat
    // `new_with_waker` shim.
    let wakers_from_main: String = actors
        .iter()
        .filter(|a| a.is_waker_slot)
        .map(|a| {
            if a.is_main {
                format!("{}: main_waker,", a.name)
            } else {
                format!("{}: None,", a.name)
            }
        })
        .collect::<Vec<_>>()
        .join("\n");

    // `Wakers { all slots: None }` for the `new` shim.
    let wakers_all_none: String = actors
        .iter()
        .filter(|a| a.is_waker_slot)
        .map(|a| format!("{}: None,", a.name))
        .collect::<Vec<_>>()
        .join("\n");

    // Generate per-actor directory creation
    // Each actor gets its own Directory with dedicated SPSC handles
    let create_dirs: String = actors
        .iter()
        .map(|actor| {
            let fields: String = actors
                .iter()
                .map(|target| format!("{name}: {name}_builder.add_producer(),", name = target.name))
                .collect::<Vec<_>>()
                .join("\n                    ");
            format!(
                "let {actor_name}_dir = Directory {{
                    {fields}
                }};",
                actor_name = actor.name
            )
        })
        .collect::<Vec<_>>()
        .join("\n");

    // Generate Troupe struct init
    let troupe_init: String = actors
        .iter()
        .map(|a| format!("{name}_builder, {name}_dir,", name = a.name))
        .collect::<Vec<_>>()
        .join("\n");

    // Seal the same topology for both scoped and externally driven execution.
    let build_schedulers: String = actors
        .iter()
        .map(|a| format!("let {name}_s = self.{name}_builder.build();", name = a.name))
        .collect::<Vec<_>>()
        .join("\n");

    let move_dirs: String = actors
        .iter()
        .map(|a| format!("let {name}_dir = self.{name}_dir;", name = a.name))
        .collect::<Vec<_>>()
        .join("\n");

    let spawns: String = actors
        .iter()
        .filter(|a| !a.is_main)
        .map(|a| {
            let (name, ty) = (&a.name, &a.ty);
            format!(
                r#"
                ::actor_scheduler::WorkerSpawner::spawn(&workers, move || {{
                    let mut actor = <{ty} as ::actor_scheduler::TroupeActor<Directory>>::new({name}_dir);
                    let mut scheduler = {name}_s;
                    scheduler.run(&mut actor);
                }});
                "#
            )
        })
        .collect::<Vec<_>>()
        .join("\n");

    // The main actor stays with the caller.
    let main = actors.iter().find(|a| a.is_main).unwrap();
    let (main_name, main_ty) = (&main.name, &main.ty);
    // Generate shutdown method - sends in reverse declaration order (last started = first stopped)
    let shutdown_impl = actors
        .iter()
        .rev()
        .map(|a| {
            format!(
                "let _ = self.{name}.send(::actor_scheduler::Message::Shutdown);",
                name = a.name
            )
        })
        .collect::<Vec<_>>()
        .join("\n");

    format!(
        r#"
        /// Directory containing handles to all actors in this troupe.
        ///
        /// With SPSC channels, each actor gets its OWN Directory instance
        /// where each handle is a dedicated SPSC channel to the target actor.
        pub struct Directory {{
            {dir_fields}
        }}

        impl Directory {{
            /// Initiate graceful shutdown of all actors in this troupe.
            ///
            /// Sends `Message::Shutdown` to each actor in reverse declaration order.
            /// Uses this handle's doorbell (MPSC) for each target actor.
            pub fn shutdown(&self) {{
                {shutdown_impl}
            }}
        }}

        /// Handles exposed to parent troupes.
        pub struct ExposedHandles {{
            {exposed_fields}
        }}

        /// Wake handlers for the troupe's waker-slot actors ([main] / [waker]).
        ///
        /// One optional field per slot: `Some(waker)` wires that `WakeHandler`
        /// into every inbound handle of the actor, so a send interrupts the
        /// `handle_os()` poll it is blocked in; `None` leaves it doorbell-only.
        #[derive(Default)]
        pub struct Wakers {{
            {wakers_fields}
        }}

        /// Troupe manages actor group lifecycle.
        ///
        /// Stores [`ActorBuilder`]s until `launch()` so that `exposed()` can
        /// register additional producers. Builders are consumed by `launch()`
        /// which seals the registries and spawns the actor threads.
        pub struct Troupe {{
            {builder_fields}
            {dir_storage_fields}
        }}

        impl Troupe {{
            /// Create a new troupe, wiring a wake handler into each waker slot.
            ///
            /// This is phase 1 of two-phase initialization:
            /// 1. `new_with_wakers()` - create builders and per-actor directories
            /// 2. `exposed()` - (optional) create handles for parent troupe
            /// 3. `play()` - build schedulers, spawn threads, run actors
            pub fn new_with_wakers(wakers: Wakers) -> Self {{
                {create_builders}

                // Each actor gets its own Directory with dedicated SPSC handles
                {create_dirs}

                Self {{
                    {troupe_init}
                }}
            }}

            /// Create a new troupe with a wake handler for the [main] actor only.
            ///
            /// Back-compat shim: all other waker slots get `None`.
            pub fn new_with_waker(main_waker: Option<::std::sync::Arc<dyn ::actor_scheduler::WakeHandler>>) -> Self {{
                Self::new_with_wakers(Wakers {{
                    {wakers_from_main}
                }})
            }}

            /// Create a new troupe without any wake handlers.
            pub fn new() -> Self {{
                Self::new_with_wakers(Wakers {{
                    {wakers_all_none}
                }})
            }}

            /// Create exposed handles by adding new SPSC producers.
            ///
            /// Each call creates a fresh set of handles with dedicated channels.
            /// Must be called before `launch()` or `play()` consumes the builders.
            pub fn exposed(&mut self) -> ExposedHandles {{
                ExposedHandles {{
                    {exposed_add_producer}
                }}
            }}

            /// Seal the directories, start each worker, and return the main
            /// scheduler and actor to the calling execution environment.
            #[must_use]
            pub fn launch(self, workers: impl ::actor_scheduler::WorkerSpawner)
                -> (::actor_scheduler::SchedulerFor<{main_ty}>, {main_ty})
            {{
                {build_schedulers}
                {move_dirs}
                {spawns}
                let actor = <{main_ty} as ::actor_scheduler::TroupeActor<Directory>>::new({main_name}_dir);
                ({main_name}_s, actor)
            }}

            /// Drive the main actor on this thread and join all workers on exit.
            pub fn play(self) -> ::std::result::Result<(), ::std::boxed::Box<dyn ::std::error::Error + Send + Sync>> {{
                ::std::thread::scope(|scope| {{
                    let (mut scheduler, mut actor) = self.launch(scope);
                    scheduler.run(&mut actor);
                    Ok(())
                }})
            }}
        }}

        /// Convenience function: creates troupe and runs it.
        pub fn run() -> ::std::result::Result<(), ::std::boxed::Box<dyn ::std::error::Error + Send + Sync>> {{
            Troupe::new().play()
        }}
        "#,
    )
    .parse()
    .expect("failed to parse generated troupe code")
}

// ────────────────────────────────────────────────────────────────────────────
// ports! — the output word and its wiring
// ────────────────────────────────────────────────────────────────────────────

/// One declared port: field name, message type.
struct Port {
    name: String,
    ty: String,
}

/// Generates an actor's output word and the wiring that delivers it.
///
/// A Mealy actor returns its output instead of sending it, so every actor needs two types
/// that are pure boilerplate: an output word with one optional slot per downstream port, and
/// a wiring that delivers each set port and **leaves blocked ones in place**. Writing them by
/// hand is repetitive and quietly dangerous — a port omitted from `flush` is a message that
/// vanishes with no error anywhere.
///
/// # Syntax
///
/// ```text
/// ports! {
///     App {
///         engine: Render,
///         write: Echo,
///     }
/// }
/// ```
///
/// # Generates
///
/// - `pub struct AppOut` — one `Option<T>` per port, `#[derive(Default)]` for the silent
///   transition.
/// - `pub struct AppWiring` — one `SpscSender<T>` per port. Every port parks the actor when its
///   target is full.
/// - `impl Wiring for AppWiring` — `flush` delivering each port via `mealy::send_port` and
///   combining the outcomes, so a partial flush falls out: the ports that fit go now, the rest
///   wait.
///
/// # Panics
///
/// At expansion time, on malformed syntax or a port attribute. Ports have none.
#[proc_macro]
pub fn ports(input: TokenStream) -> TokenStream {
    let mut tokens = input.into_iter().peekable();

    let base = match tokens.next() {
        Some(TokenTree::Ident(id)) => id.to_string(),
        other => panic!("ports!: expected an actor name, found {other:?}"),
    };

    let body = match tokens.next() {
        Some(TokenTree::Group(g)) if g.delimiter() == Delimiter::Brace => g.stream(),
        _ => panic!("ports!: expected `{{ ... }}` after `{base}`"),
    };

    let ports = parse_ports(body, &base);

    render_ports(&base, &ports)
}

/// Parse the `name: Type,` list inside the braces.
fn parse_ports(body: TokenStream, base: &str) -> Vec<Port> {
    let mut ports: Vec<Port> = Vec::new();
    let mut tokens = body.into_iter().peekable();

    while let Some(tok) = tokens.next() {
        let name = match tok {
            TokenTree::Ident(id) => id.to_string(),
            TokenTree::Punct(_) => continue, // trailing / separating commas
            other => panic!("ports! `{base}`: expected a port name, found {other:?}"),
        };

        match tokens.next() {
            Some(TokenTree::Punct(p)) if p.as_char() == ':' => {}
            _ => panic!("ports! `{base}`: expected `:` after port `{name}`"),
        }

        // The type runs until a comma or an attribute bracket, so generics pass through.
        let mut ty_tokens = Vec::new();
        loop {
            match tokens.peek() {
                Some(TokenTree::Punct(p)) if p.as_char() == ',' => break,
                Some(TokenTree::Group(g)) if g.delimiter() == Delimiter::Bracket => break,
                None => break,
                Some(_) => {}
            }
            if let Some(tok) = tokens.next() {
                ty_tokens.push(tok);
            }
        }
        let ty = ty_tokens
            .into_iter()
            .map(|t| t.to_string())
            .collect::<Vec<_>>()
            .join("");
        assert!(
            !ty.is_empty(),
            "ports! `{base}`: expected a type after `{name}:`"
        );

        if let Some(TokenTree::Group(g)) = tokens.peek() {
            panic!(
                "ports! `{base}`: `{name}` has {g}, but ports take no attributes; every port parks"
            );
        }

        ports.push(Port { name, ty });
    }

    assert!(!ports.is_empty(), "ports! `{base}`: declares no ports");
    ports
}

/// Emit the output word, the wiring, and their impls.
fn render_ports(base: &str, ports: &[Port]) -> TokenStream {
    let out_name = format!("{base}Out");
    let wiring_name = format!("{base}Wiring");

    let out_fields = ports
        .iter()
        .map(|p| {
            format!(
                "    /// The `{}` port.\n    pub {}: ::core::option::Option<{}>,",
                p.name, p.name, p.ty
            )
        })
        .collect::<Vec<_>>()
        .join("\n");

    let wiring_fields = ports
        .iter()
        .map(|p| {
            format!(
                "    /// Target of the `{}` port.\n    pub {}: ::actor_scheduler::spsc::SpscSender<{}>,",
                p.name, p.name, p.ty
            )
        })
        .collect::<Vec<_>>()
        .join("\n");

    let sends = ports
        .iter()
        .map(|p| {
            format!(
                "            ::actor_scheduler::mealy::send_port(&mut out.{0}, &self.{0}),",
                p.name
            )
        })
        .collect::<Vec<_>>()
        .join("\n");

    format!(
        r#"
/// Output word for `{base}`: one optional slot per port.
///
/// `Default` is the silent transition — every port unset.
#[derive(Default)]
pub struct {out_name} {{
{out_fields}
}}

/// Where `{base}`'s output ports go.
pub struct {wiring_name} {{
{wiring_fields}
}}

impl ::actor_scheduler::mealy::Wiring for {wiring_name} {{
    type Out = {out_name};

    fn flush(&mut self, out: &mut {out_name}) -> ::actor_scheduler::mealy::Flush {{
        ::actor_scheduler::mealy::all([
{sends}
        ])
    }}
}}
"#,
    )
    .parse()
    .expect("ports!: failed to parse generated code")
}
