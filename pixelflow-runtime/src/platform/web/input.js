// Negative codes are named keys in src/platform/web/events.rs.
const named = new Map([
    ["Enter",-1], ["Escape",-2], ["Backspace",-3], ["Tab",-4],
    ["ArrowLeft",-5], ["ArrowRight",-6], ["ArrowUp",-7], ["ArrowDown",-8],
    ["Home",-9], ["End",-10], ["PageUp",-11], ["PageDown",-12],
    ["Delete",-13], ["Insert",-14],
    ...Array.from({length:12},(_,i)=>["F"+(i+1),-15-i]),
]);

function mods(e) {
    return +e.shiftKey | (e.ctrlKey<<1) | (e.altKey<<2) | (e.metaKey<<3);
}

function point(canvas,e) {
    const {left,top,width,height} = canvas.getBoundingClientRect();
    if (!(width>0 && height>0)) throw Error("Cannot locate input on an empty canvas");
    const pixel = (offset,size,extent) => Math.max(0,Math.min(extent-1,Math.floor(offset*extent/size)));
    return [pixel(e.clientX-left,width,canvas.logicalWidth ?? canvas.width),
            pixel(e.clientY-top,height,canvas.logicalHeight ?? canvas.height)];
}

// Coalesce layout changes at refresh. Track density separately, since moving
// a window between displays need not change its CSS box.
export function followMount(mount, signal, [width, height], notify) {
    let box, scale = 1;
    const observer = new ResizeObserver(([entry]) => { box = entry.contentRect; });
    observer.observe(mount);
    signal.addEventListener("abort", () => observer.disconnect(), {once:true});
    return () => {
        if (!box) return;
        const w = Math.round(box.width), h = Math.round(box.height);
        if (width === w && height === h && scale === window.devicePixelRatio) return;
        width = w;
        height = h;
        scale = window.devicePixelRatio;
        notify(w, h, scale);
    };
}

// Check at swap time: focus may change while a GPU renderer initializes.
export function replaceCanvas(mount,canvas) {
    const previous=mount.querySelector("canvas");
    const transfer=previous && previous===mount.getRootNode().activeElement;
    mount.replaceChildren(canvas);
    if (transfer) canvas.focus({preventScroll:true});
}

// Listen on the stable mount because changing renderers replaces the canvas.
export function installInput({mount,app,signal,fail,activate,invalidate}) {
    function listen(target,type,handle) {
        target.addEventListener(type,e=>{
            try { handle(e); }
            catch (error) { fail(error); }
        },{signal,passive:false});
    }

    let releaseTab=false;
    listen(mount,"focusin",()=>{ releaseTab=false; });
    listen(mount,"keydown",e=>{
        if (e.defaultPrevented || e.isComposing || e.ctrlKey || e.altKey || e.metaKey) return;
        if (e.target.isContentEditable || e.target.closest?.("input,textarea,select,button,a")) return;
        if (e.key==="Tab") {
            if (e.shiftKey || releaseTab || !app.wants_tab?.()) return;
        }
        // Escape still reaches the application (cancel, back, pause).
        releaseTab=e.key==="Escape";
        const code = named.get(e.key) ?? ([...e.key].length===1 ? e.key.codePointAt(0) : undefined);
        if (code===undefined) return;
        e.preventDefault();
        if (e.repeat) return;
        activate();
        app.key(code,mods(e));
        invalidate();
    });

    let held;
    function release() {
        if (!held) return;
        const {id,button,xy,flags} = held;
        held=undefined;
        if (mount.hasPointerCapture(id)) mount.releasePointerCapture(id);
        app.mouse_button(false,button,...xy,flags);
        invalidate();
    }
    listen(mount,"pointerdown",e=>{
        if (held || !e.isPrimary || !(e.target instanceof HTMLCanvasElement)) return;
        // DOM codes stay in the runtime ABI; events.rs translates them to MouseButton.
        const button = e.pointerType==="touch" ? 0 : e.button;
        if (!Number.isInteger(button) || button<0 || button>255) throw Error("Invalid pointer button");
        e.preventDefault();
        activate();
        // preventDefault suppresses the normal focus change away from form controls.
        e.target.focus({preventScroll:true});
        mount.setPointerCapture(e.pointerId);
        const xy=point(e.target,e);
        held={id:e.pointerId,button,xy,flags:mods(e)};
        app.mouse_button(true,button,...xy,held.flags);
        invalidate();
    });
    listen(mount,"pointermove",e=>{
        if (!e.isPrimary || (held ? held.id!==e.pointerId : e.pointerType==="touch")) return;
        const canvas=mount.querySelector("canvas");
        if (!canvas) return;
        const xy=point(canvas,e);
        if (held) { held.xy=xy; held.flags=mods(e); }
        app.mouse_move(...xy,mods(e));
        invalidate();
    });
    listen(mount,"pointerup",e=>{
        if (held?.id!==e.pointerId) return;
        held.xy=point(mount.querySelector("canvas"),e);
        held.flags=mods(e);
        release();
        // Some browsers grant user activation only on touch release.
        if (e.pointerType==="touch") activate();
    });
    for (const type of ["pointercancel","lostpointercapture"]) {
        listen(mount,type,e=>{ if (held?.id===e.pointerId) release(); });
    }
    listen(mount,"contextmenu",e=>e.preventDefault());
    listen(mount,"wheel",e=>{
        if (e.ctrlKey || !(e.target instanceof HTMLCanvasElement)) return;
        e.preventDefault();
        app.mouse_scroll(e.deltaX,-e.deltaY,...point(e.target,e),mods(e));
        invalidate();
    });
    listen(window,"blur",()=>{ release(); app.window_focus(false); invalidate(); });
    listen(window,"focus",()=>{ app.window_focus(true); invalidate(); });
}
