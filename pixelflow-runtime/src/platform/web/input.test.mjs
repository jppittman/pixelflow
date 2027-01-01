import assert from "node:assert/strict";
import test from "node:test";
import {followMount,installInput,replaceCanvas} from "./input.js";

class Canvas {
    width=960;
    height=540;
    getBoundingClientRect() { return {left:20,top:10,width:480,height:270}; }
    focus() { this.focused=true; }
}

function fixture(usesTab=false) {
    globalThis.HTMLCanvasElement=Canvas;
    const listeners=new Map(), calls=[];
    const canvas=new Canvas();
    const globalListeners=new Map();
    globalThis.window={addEventListener(type,fn) { globalListeners.set(type,fn); }};
    const mount={
        addEventListener(type,fn) { listeners.set(type,fn); },
        querySelector() { return canvas; },
        contains(target) { return target===canvas; },
        setPointerCapture(id) { this.capture=id; },
        hasPointerCapture(id) { return this.capture===id; },
        releasePointerCapture() { this.capture=null; },
    };
    const app=new Proxy({}, {get:(_,name)=>name==="wants_tab" ? ()=>usesTab :
        (...args)=>calls.push([name,...args])});
    installInput({mount,app,activate(){},invalidate(){},fail(error){throw error;}});
    function fire(type,props={}) {
        const event={target:canvas,clientX:181,clientY:266.5,pointerId:1,
            isPrimary:true,pointerType:"mouse",button:0,preventDefault(){},...props};
        if (mount.contains(event.target)) listeners.get(type)?.(event);
        globalListeners.get(type)?.(event);
    }
    return {fire,calls,canvas};
}

test("mouse coordinates use the canvas extent at the internal browser ABI",()=>{
    const {fire,calls}=fixture();
    fire("pointerdown",{button:2});
    fire("pointermove",{clientX:199});
    fire("pointerup",{button:2,clientX:199});
    fire("lostpointercapture");
    assert.deepEqual(calls,[
        ["mouse_button",true,2,322,513,0],
        ["mouse_move",358,513,0],
        ["mouse_button",false,2,358,513,0],
    ]);
});

test("extra mouse buttons preserve identity across release and cancellation at the ABI",()=>{
    for (const button of [3,4,5,6,255]) {
        const {fire,calls}=fixture();
        fire("pointerdown",{button});
        fire("pointerup",{button});
        fire("pointerdown",{button});
        fire("pointercancel",{button:-1});
        fire("lostpointercapture",{button:-1});
        const pair=[true,false].map(down=>["mouse_button",down,button,322,513,0]);
        assert.deepEqual(calls,[...pair,...pair]);
    }
});

test("one touch activates once and cancellation releases capture",()=>{
    const {fire,calls}=fixture();
    const touch={pointerType:"touch"};
    fire("pointerdown",touch);
    fire("pointerdown",{...touch,pointerId:2,isPrimary:false});
    fire("pointerup",{...touch,pointerId:2,isPrimary:false});
    fire("pointercancel",touch);
    fire("lostpointercapture",touch);
    fire("pointerdown",touch);
    fire("pointerup",touch);
    const press=[true,false].map(down=>["mouse_button",down,0,322,513,0]);
    assert.deepEqual(calls,[...press,...press]);
});

test("keyboard preserves Unicode and navigation and skips repeats and browser shortcuts",()=>{
    const {fire,calls}=fixture();
    fire("keydown",{key:"A",shiftKey:true});
    fire("keydown",{key:"é"});
    fire("keydown",{key:"ArrowRight"});
    fire("keydown",{key:"F2"});
    fire("keydown",{key:"p",repeat:true});
    fire("keydown",{key:"r",metaKey:true});
    assert.deepEqual(calls,[["key",65,1],["key",233,0],["key",-6,0],["key",-16,0]]);
});

test("only opted-in plain Tab is captured and Escape releases browser focus",()=>{
    for (const usesTab of [true,false]) {
        const {fire,calls}=fixture(usesTab);
        let prevented=0;
        const tab=shiftKey=>fire("keydown",{key:"Tab",shiftKey,preventDefault(){prevented++;}});
        tab(false);
        tab(true);
        fire("keydown",{key:"Escape"});
        tab(false);
        assert.equal(prevented,Number(usesTab));
        assert.deepEqual(calls,usesTab ? [["key",-4,0],["key",-2,0]] : [["key",-2,0]]);
    }
});

test("gameplay keys belong to the focused mount",()=>{
    const {fire,calls}=fixture(true);
    for (const key of ["p","Tab","Escape","ArrowDown"," "]) {
        fire("keydown",{key,target:{},preventDefault(){assert.fail("captured "+key);}});
    }
    assert.deepEqual(calls,[]);
    fire("keydown",{key:"p"});
    assert.deepEqual(calls,[["key",112,0]]);
});

function rendererFixture() {
    const root={activeElement:null};
    const mount={
        querySelector() { return this.canvas; },
        getRootNode() { return root; },
        replaceChildren(canvas) {
            if (root.activeElement===this.canvas) root.activeElement=null;
            this.canvas=canvas;
        },
    };
    const canvas=()=>({focus() { root.activeElement=this; }});
    const simd=canvas(), gpu=canvas();
    replaceCanvas(mount,simd);
    assert.equal(root.activeElement,null);
    return {root,mount,simd,gpu};
}

test("renderer swaps transfer canvas focus in both directions",()=>{
    const {root,mount,simd,gpu}=rendererFixture();
    simd.focus();
    replaceCanvas(mount,gpu);
    assert.equal(root.activeElement,gpu);
    replaceCanvas(mount,simd);
    assert.equal(root.activeElement,simd);
});

test("renderer swaps preserve focus on external controls and the mount",()=>{
    const {root,mount,simd,gpu}=rendererFixture();
    const selector={};
    root.activeElement=selector;
    replaceCanvas(mount,gpu);
    assert.equal(root.activeElement,selector);
    root.activeElement=mount;
    replaceCanvas(mount,simd);
    assert.equal(root.activeElement,mount);
});

test("a frame uses its logical size for pointer events after a density change",()=>{
    const {fire,calls,canvas}=fixture();
    canvas.logicalWidth=480;
    canvas.logicalHeight=270;
    fire("pointermove");
    assert.deepEqual(calls,[["mouse_move",161,256,0]]);
});

test("layout and density changes coalesce at refresh and stop with the window",()=>{
    const mount={}, changes=[], controller=new AbortController();
    let layout, disconnected=false;
    globalThis.window={devicePixelRatio:1};
    globalThis.ResizeObserver=class {
        constructor(next) { layout=(width,height)=>next([{contentRect:{width,height}}]); }
        observe(target) { assert.equal(target,mount); }
        disconnect() { disconnected=true; }
    };
    const refresh=followMount(mount,controller.signal,[960,540],(...args)=>changes.push(args));
    layout(960,540);
    refresh();
    layout(900,500);
    layout(800.1,450.4);
    refresh();
    refresh();
    window.devicePixelRatio=2;
    refresh();
    assert.deepEqual(changes,[[800,450,1],[800,450,2]]);
    controller.abort();
    assert.ok(disconnected);
});
