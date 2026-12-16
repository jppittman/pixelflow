# Core Term direct macOS distribution

## Rebuild the unsigned local app

Use a clean disposable checkout at c6dc053449e3f2b7f09e08499ab5177eef3ed329 on Apple Silicon with stable Rust 1.100.0, the existing Apple linker, cached Cargo dependencies and both Git LFS objects. Run from the repository root in Bash. The build script recreates CoreTerm.app and can delete an existing bundle. A fresh target directory ensures the plist generator runs. This reproduces the procedure, with no guarantee of identical bytes across SDKs.

```bash
set -euo pipefail
test ! -e CoreTerm.app
export CARGO_TARGET_DIR="$(mktemp -d)"
test -d "$CARGO_TARGET_DIR"
RUSTC_WRAPPER= CARGO_NET_OFFLINE=true cargo +stable rustc --frozen --release -p core-term --bin core-term -- -C link-arg=-Wl,-no_adhoc_codesign
d=CoreTerm.app/Contents
install -m755 "$CARGO_TARGET_DIR/release/core-term" "$d/MacOS/CoreTerm"
for f in assets/icons/icon.icns pixelflow-graphics/assets/NotoSansMono-Regular.ttf; do
  h=$(git show "HEAD:$f" | awk -F: '/^oid sha256:/{print $2}')
  [[ "$h" =~ ^[0-9a-f]{64}$ ]]
  p="$(git rev-parse --git-common-dir)/lfs/objects/${h:0:2}/${h:2:2}/$h"
  if [[ ! -f "$p" ]]; then p="$f"; fi
  install -m644 "$p" "$d/Resources/${f##*/}"
  echo "$h  $d/Resources/${f##*/}" | shasum -a256 -c -
done
plutil -lint "$d/Info.plist"
otool -l "$d/MacOS/CoreTerm" | awk '/LC_CODE_SIGNATURE/{exit 1}'
```

The local run used the previously empty default target.noindex. Keep the unsigned copy for inspection. Apple Silicon can reject it at launch. CI uses the same unsigned linker option on fresh hosted runners with LFS checkout and locked dependencies. It mirrors the xtask bundle layout and rejects any signature on the reconstructed executable. CI requires network access.

## Automated unsigned release test

On macOS with the unsigned bundle above, run this offline from the repository root.

```bash
python3 -B -m unittest discover -v -s .github -p 'test_*.py'
```

The tests use synthetic release metadata and a temporary fake gh command with a minimal environment. They feed a local ZIP through the production receiver, reject wrong run IDs, attempts, revisions, malformed IDs and digests, compare the reconstructed bundle byte for byte and check the executable mode and absence of a signature. No GitHub or Apple account is needed locally.

### Test on GitHub without a release

1. Once these files are reviewed and present on the default branch, leave MACOS_SIGNING and MACOS_NOTARIZE unset or false. No environment, personal token, signing secrets, release or tag is needed. GitHub supplies its own temporary read token for checkout and artifact retrieval. Public repository artifacts may be downloaded by others.
2. In Actions select **Core Term macOS release**, choose **Run workflow** and select main. Pushes to main also run this automatically. Other refs fail the default-branch condition. Manual and push events cannot enter distribute, even if a switch is later enabled.
3. Expect authorize, package and dry-run to succeed and distribute to be skipped. Check the synthetic gate tests, the four offline test methods and the SHA-256 printed by both macOS jobs. The second runner downloads macos-input-<attempt> by ID and checks the originating run and attempt. Look for “Unsigned CoreTerm reconstruction passed” in the summary. No environment approval should appear. Rerun all jobs together to create a fresh attempt-specific artifact.
4. These paths exercise real artifact transfer but simulate release metadata. Only an actual release notification exercises the live tag and release API and workflow_run context. A release with signing off runs the same unsigned checks. No job here creates a release or attaches a release asset.

## Rolling releases and solo ownership

Use a distinct tag named `rolling-<40 lowercase hex digits of the main commit>` per release. The gate also accepts vMAJOR.MINOR.PATCH. Protect both rolling-* and v* against replacement and deletion. A floating latest label can point readers to a release, but cannot authorize signing. The default-branch workflow requires a successful same-repository release event from the expected notification workflow, a published non-draft, non-prerelease release, and matching tag, notification and workflow SHAs. If main advances before the downstream run starts, the old candidate fails closed. After the run starts its SHA is pinned. The signer rechecks the tag and release after approval. Push tests run for every main revision without releasing it. A rapid stream of pushes costs two macOS runners per run.

The repository's Presubmit Tests workflow runs on PRs. With direct pushes and admin bypass allowed, main membership does not prove those checks passed. The release tests cover packaging and trust boundaries, not the whole workspace or launching a signed app. For stronger coverage, require a PR with zero required approving reviews, enforce checks for admins and remove bypass. Until then use a PR voluntarily and verify exact-revision CI before approval. Do not make the main-only dry run a required PR check. Consider a separate exact-SHA application test job if direct pushes remain routine.

## Enable only after review

1. Protect the default branch, workflow files, scripts, entitlement policy and release tags. Review dependencies and restrict tag creation to the owner. The notification has no permissions and supplies no artifacts. The release job always rebuilds from the trusted revision and requires the unsigned dry run to pass.
2. For a solo owner, restrict the macos-release environment to the protected main branch only, no tags. If supported, require the owner as reviewer, allow self-review and disable deployment bypass. This adds a deliberate pause for checking the caller, SHA, tests and artifact digest. It cannot defend against compromise of that same account. A rule requiring independent approval would block a sole reviewer. Switch to independent approval with self-review disabled when a second trusted maintainer is available. Keep signing disabled if the available controls are insufficient. Other default-branch workflows can request this environment, including pull_request_target. Reject unexpected requests and keep credentials exclusively in this environment. Use disposable hosted runners.
3. Environment secrets `MACOS_P12_BASE64` and `MACOS_P12_PASSWORD` represent a base64 PKCS#12 Developer ID Application certificate with private key and its password. Set environment variable `MACOS_CERT_SHA1` to the certificate's 40 hex digit fingerprint. Check team, expiry and trust chain separately. Base64 provides no confidentiality.
4. For notarization use environment secret `NOTARY_P8_BASE64` for a base64 App Store Connect team API private key and environment variables `NOTARY_KEY_ID` and `NOTARY_ISSUER_ID`. Use a dedicated team key with the minimum role supporting notarization. Apple receives the signed ZIP. No Apple ID password is used.
5. Repository variables `MACOS_SIGNING` and `MACOS_NOTARIZE` default off. Set both to `true` for direct distribution after staging. Signing alone produces a signed-only test artifact. A published version or rolling release triggers the job, subject to approval. Drafts and prereleases cannot sign. Releases created by another workflow with GITHUB_TOKEN may suppress the event. This runs after publication and only retains Actions artifacts. Nothing attaches files to a release. Restrict artifact access and distribute only the stapled ZIP.

## Verification and limits

Before enabling signing, verify the notification payload on GitHub in staging. Confirm head_branch carries the tag, path matches the notification file, the tag commit API resolves annotated and lightweight tags, and the caller workflow_ref matches the default branch. Missing or unexpected fields block signing. Test a moved tag during approval.

- With both switches unset, manually dispatch on the default branch. Inspect the single CoreTerm executable and compare its SHA-256 with the job summary. The signing job accepts only the current run and attempt’s artifact ID and name. It reads one regular arm64 executable without extracting archive paths. It restores executable mode and reconstructs the plist and LFS resources from the trusted checkout. The plist parser intentionally fails if the build script changes format. Rerun all jobs together after failures. Confirm the signing job is skipped. Check that a PR cannot trigger either workflow and a nonmatching tag cannot enter the environment.
- Before production enablement, use a protected staging repository and controlled release to test approval rejection, missing inputs, signing, then notarization. Check the Developer ID team, timestamp, runtime flag and entitlements with codesign display and strict verification. Require Accepted status, successful stapler validation and Gatekeeper assessment. Test the quarantined download on a clean Mac, including keyboard input, shell startup and rendering. Reject failed or timed-out submissions and inspect Apple's submission log before retrying.
- PixelFlow maps anonymous writable pages then changes them to executable in pixelflow-codegen/src/emit/executable/macos.rs. The policy grants only com.apple.security.cs.allow-unsigned-executable-memory. This weakens executable memory protection. The backend does not use MAP_JIT. Revisit the exception if it changes. No library validation or debugger exceptions are granted.
- The reusable job is restricted to this caller and fixed Core Term policy. The artifact digest detects substitution after packaging. It cannot prove a compromised compiler or build job produced legitimate code. Independently review the binary before approving. The signing job handles one flat app with no nested code or symlinks. Review nested signing order before adding helpers or frameworks. Pin and review action revisions and monitor runner, Rust and Xcode drift. A compromised build can supply malicious code for signing even on a separate runner.
- iOS needs a device target, compatible runtime and UI, app ID, provisioning and platform signing. Mac App Store distribution needs sandbox and PTY/JIT feasibility review, store certificates, provisioning, packaging and App Store Connect submission. Neither path is configured.
