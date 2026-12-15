# pixelflow-runtime/src/engine_troupe/launch

**Is.** Target-specific engine startup.

## Owns
Selection of platform operations, waker and renderer completion route.

## Never
Never wait for renderer setup on the browser principal.

## Contract
Native launch uses a forwarder. Browser launch connects the renderer directly to the coordinator.

## Enforced by
Runtime topology tests and the browser startup check in scripts/foldlight-tabs.mjs.

## Behind
Browser worker lifetime follows the page.

## Decided in
[PixelFlow architecture](../../../../docs/MASTER_PLAN.md).
