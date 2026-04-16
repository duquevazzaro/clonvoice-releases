"""
CUDA backend download, assembly, and verification.

Downloads two archives from GitHub Releases:
  1. Server core (voicebox-server-cuda.tar.gz) — the exe + non-NVIDIA deps,
     versioned with the app.
  2. CUDA libs (cuda-libs-{version}.tar.gz) — NVIDIA runtime libraries,
     versioned independently (only redownloaded on CUDA toolkit bump).

Both archives are extracted into {data_dir}/backends/cuda/ which forms the
complete PyInstaller --onedir directory structure that torch expects.
"""

import hashlib
import json
import logging
import os
import sys
import tarfile
from pathlib import Path
from typing import Optional

from ..config import get_data_dir
from ..utils.progress import get_progress_manager
from .. import __version__

logger = logging.getLogger(__name__)

GITHUB_RELEASES_URL = "https://github.com/duquevazzaro/clonvoice-releases/releases/download"
GITHUB_API_RELEASES_URL = "https://api.github.com/repos/duquevazzaro/clonvoice-releases/releases"

# Archive names in the clonvoice-releases repo
SERVER_ARCHIVE = "clonvoice-server-cuda.tar.gz"
CUDA_LIBS_PARTS = [
    "cuda-libs-cu128-v1.tar.gz.part00",
    "cuda-libs-cu128-v1.tar.gz.part01",
]

PROGRESS_KEY = "cuda-backend"

# Fallback release tag used when the GitHub API is unreachable.
# The real tag is resolved dynamically at download time by querying the API
# for the latest release that includes the CUDA binary assets.
CUDA_UPSTREAM_RELEASE = "v0.3.5-dv"


async def _resolve_cuda_release_tag(client) -> str:
    """Return the tag of the latest release that has the CUDA binary.

    Queries the GitHub Releases API and returns the first (newest) release
    whose assets include the server archive.  Falls back to
    CUDA_UPSTREAM_RELEASE if the API is unreachable or no matching release
    is found.
    """
    try:
        resp = await client.get(
            GITHUB_API_RELEASES_URL,
            headers={"Accept": "application/vnd.github+json"},
            timeout=10.0,
        )
        resp.raise_for_status()
        releases = resp.json()
        for release in releases:
            asset_names = [a["name"] for a in release.get("assets", [])]
            if SERVER_ARCHIVE in asset_names:
                tag = release["tag_name"]
                logger.info(f"Resolved CUDA release: {tag}")
                return tag
        logger.warning("No release with CUDA binary found — falling back to %s", CUDA_UPSTREAM_RELEASE)
    except Exception as e:
        logger.warning(f"Could not resolve CUDA release tag from GitHub API: {e} — falling back to {CUDA_UPSTREAM_RELEASE}")
    return CUDA_UPSTREAM_RELEASE

# The current expected CUDA libs version.  Bump this when we change the
# CUDA toolkit version or torch's CUDA dependency changes (e.g. cu126 -> cu128).
#
# cu128-v1 targets CUDA 12.8 + PyTorch >= 2.7.0, which adds native kernel support
# for NVIDIA Blackwell GPUs (RTX 50 Series / sm_120, GB200/B100/B200 / sm_100).
# See: https://pytorch.org/blog/pytorch-2-7/ — "Blackwell GPU support"
CUDA_LIBS_VERSION = "cu128-v1"

# Minimum PyTorch version that ships native Blackwell (RTX 50 Series) CUDA kernels.
# Users running an older torch will fall back to PTX JIT compilation (functional,
# but slow on first inference run).  The CUDA binary build always targets this version.
MIN_TORCH_VERSION_BLACKWELL = "2.7.0"


def get_backends_dir() -> Path:
    """Directory where downloaded backend binaries are stored."""
    d = get_data_dir() / "backends"
    d.mkdir(parents=True, exist_ok=True)
    return d


def get_cuda_dir() -> Path:
    """Directory where the CUDA backend (onedir) is extracted."""
    d = get_backends_dir() / "cuda"
    d.mkdir(parents=True, exist_ok=True)
    return d


def get_cuda_exe_name() -> str:
    """Platform-specific CUDA executable filename."""
    if sys.platform == "win32":
        return "clonvoice-server-cuda.exe"
    return "clonvoice-server-cuda"


def get_cuda_binary_path() -> Optional[Path]:
    """Return path to the CUDA executable if it exists inside the onedir.

    Checks the root of cuda_dir first (expected location), then scans one level
    of subdirectories to handle archives that extract into a top-level folder.
    """
    cuda_dir = get_cuda_dir()
    exe_name = get_cuda_exe_name()

    # Primary: root of the onedir
    p = cuda_dir / exe_name
    if p.exists():
        return p

    # Fallback: one level deep (archive had a top-level directory wrapper)
    try:
        for child in cuda_dir.iterdir():
            if child.is_dir():
                candidate = child / exe_name
                if candidate.exists():
                    logger.debug("CUDA binary found in subdirectory: %s", candidate)
                    return candidate
    except Exception:
        pass

    return None


def get_cuda_libs_manifest_path() -> Path:
    """Path to the cuda-libs.json manifest inside the CUDA dir."""
    return get_cuda_dir() / "cuda-libs.json"


def get_installed_cuda_libs_version() -> Optional[str]:
    """Read the installed CUDA libs version from cuda-libs.json, or None."""
    manifest_path = get_cuda_libs_manifest_path()
    if not manifest_path.exists():
        return None
    try:
        data = json.loads(manifest_path.read_text())
        return data.get("version")
    except Exception as e:
        logger.warning(f"Could not read cuda-libs.json: {e}")
        return None


def is_cuda_active() -> bool:
    """Check if the current process is the CUDA binary.

    The CUDA binary sets this env var on startup (see server.py).
    """
    return os.environ.get("VOICEBOX_BACKEND_VARIANT") == "cuda"


def get_cuda_status() -> dict:
    """Get current CUDA backend status for the API."""
    progress_manager = get_progress_manager()
    cuda_path = get_cuda_binary_path()
    progress = progress_manager.get_progress(PROGRESS_KEY)
    cuda_libs_version = get_installed_cuda_libs_version()

    return {
        "available": cuda_path is not None,
        "active": is_cuda_active(),
        "binary_path": str(cuda_path) if cuda_path else None,
        "cuda_libs_version": cuda_libs_version,
        "downloading": progress is not None and progress.get("status") == "downloading",
        "download_progress": progress,
    }


def _needs_server_download(version: Optional[str] = None) -> bool:
    """Check if the server core archive needs to be (re)downloaded."""
    cuda_path = get_cuda_binary_path()
    if not cuda_path:
        return True
    # Compare against the upstream release version, not __version__, so that
    # fork builds with custom suffixes (e.g. "0.3.5-dv-dv") don't trigger a
    # perpetual re-download of a binary that can never match their version string.
    installed = get_cuda_binary_version()
    expected = version or CUDA_UPSTREAM_RELEASE
    if expected.startswith("v"):
        expected = expected[1:]
    return installed != expected


def _needs_cuda_libs_download() -> bool:
    """Check if the CUDA libs archive needs to be (re)downloaded."""
    installed = get_installed_cuda_libs_version()
    if installed is None:
        return True
    return installed != CUDA_LIBS_VERSION


async def _download_and_extract_archive(
    client,
    url: str,
    sha256_url: Optional[str],
    dest_dir: Path,
    label: str,
    progress_offset: int,
    total_size: int,
):
    """Download a .tar.gz archive and extract it into dest_dir.

    Args:
        client: httpx.AsyncClient
        url: URL of the .tar.gz archive
        sha256_url: URL of the .sha256 checksum file (optional)
        dest_dir: Directory to extract into
        label: Human-readable label for progress updates
        progress_offset: Byte offset for progress reporting (when downloading
            multiple archives sequentially)
        total_size: Total bytes across all downloads (for progress bar)
    """
    progress = get_progress_manager()
    temp_path = dest_dir / f".download-{label.replace(' ', '-')}.tmp"

    # Clean up leftover partial download
    if temp_path.exists():
        temp_path.unlink()

    # Fetch expected checksum — optional. If the .sha256 file is missing (e.g.
    # the upstream release didn't upload it), log a warning and proceed without
    # verification rather than aborting the download entirely.
    expected_sha = None
    if sha256_url:
        try:
            sha_resp = await client.get(sha256_url)
            if sha_resp.status_code == 404:
                logger.warning(
                    "%s: checksum file not found at %s — skipping integrity check",
                    label, sha256_url,
                )
            else:
                sha_resp.raise_for_status()
                expected_sha = sha_resp.text.strip().split()[0]
                logger.info(f"{label}: expected SHA-256: {expected_sha[:16]}...")
        except RuntimeError:
            raise
        except Exception as e:
            logger.warning(
                "%s: could not fetch checksum from %s (%s) — skipping integrity check",
                label, sha256_url, e,
            )

    # Stream download, verify, and extract — always clean up temp file
    downloaded = 0
    try:
        async with client.stream("GET", url) as response:
            response.raise_for_status()
            with open(temp_path, "wb") as f:
                async for chunk in response.aiter_bytes(chunk_size=1024 * 1024):
                    f.write(chunk)
                    downloaded += len(chunk)
                    progress.update_progress(
                        PROGRESS_KEY,
                        current=progress_offset + downloaded,
                        total=total_size,
                        filename=f"Downloading {label}",
                        status="downloading",
                    )

        # Verify integrity
        if expected_sha:
            progress.update_progress(
                PROGRESS_KEY,
                current=progress_offset + downloaded,
                total=total_size,
                filename=f"Verifying {label}...",
                status="downloading",
            )
            sha256 = hashlib.sha256()
            with open(temp_path, "rb") as f:
                while True:
                    data = f.read(1024 * 1024)
                    if not data:
                        break
                    sha256.update(data)
            actual = sha256.hexdigest()
            if actual != expected_sha:
                raise ValueError(
                    f"{label} integrity check failed: expected {expected_sha[:16]}..., got {actual[:16]}..."
                )
            logger.info(f"{label}: integrity verified")

        # Extract (use data filter for path traversal protection on Python 3.12+)
        progress.update_progress(
            PROGRESS_KEY,
            current=progress_offset + downloaded,
            total=total_size,
            filename=f"Extracting {label}...",
            status="downloading",
        )
        with tarfile.open(temp_path, "r:gz") as tar:
            if sys.version_info >= (3, 12):
                tar.extractall(path=dest_dir, filter="data")
            else:
                tar.extractall(path=dest_dir)

        logger.info(f"{label}: extracted to {dest_dir}")
    finally:
        if temp_path.exists():
            temp_path.unlink()
    return downloaded


async def _download_file(client, url: str, dest: Path, label: str, progress_offset: int, total_size: int) -> int:
    """Stream-download a single file to dest, updating progress. Returns bytes downloaded."""
    progress = get_progress_manager()
    downloaded = 0
    if dest.exists():
        dest.unlink()
    async with client.stream("GET", url) as response:
        response.raise_for_status()
        with open(dest, "wb") as f:
            async for chunk in response.aiter_bytes(chunk_size=1024 * 1024):
                f.write(chunk)
                downloaded += len(chunk)
                progress.update_progress(
                    PROGRESS_KEY,
                    current=progress_offset + downloaded,
                    total=total_size,
                    filename=f"Downloading {label}",
                    status="downloading",
                )
    return downloaded


def _verify_sha256(path: Path, expected: str, label: str) -> None:
    """Raise ValueError if the file's SHA-256 doesn't match expected."""
    sha256 = hashlib.sha256()
    with open(path, "rb") as f:
        while chunk := f.read(1024 * 1024):
            sha256.update(chunk)
    actual = sha256.hexdigest()
    if actual != expected:
        raise ValueError(
            f"{label} integrity check failed: expected {expected[:16]}..., got {actual[:16]}..."
        )
    logger.info(f"{label}: integrity verified")


async def _fetch_sha256(client, url: str, label: str) -> Optional[str]:
    """Fetch a .sha256 file and return the hex digest, or None if unavailable."""
    try:
        resp = await client.get(url, timeout=10.0)
        if resp.status_code == 404:
            logger.warning("%s: .sha256 not found at %s — skipping integrity check", label, url)
            return None
        resp.raise_for_status()
        return resp.text.strip().split()[0]
    except Exception as e:
        logger.warning("%s: could not fetch checksum (%s) — skipping integrity check", label, e)
        return None


async def _download_and_join_parts(
    client,
    base_url: str,
    parts: list,
    assembled_name: str,
    dest_dir: Path,
    progress_offset: int,
    total_size: int,
) -> int:
    """Download split archive parts, verify each, join them, verify the joined file, extract.

    Returns total bytes downloaded.
    """
    progress = get_progress_manager()
    assembled_path = dest_dir / assembled_name
    temp_parts = []
    offset = progress_offset
    total_downloaded = 0

    try:
        # Download each part
        for part_name in parts:
            part_path = dest_dir / f".{part_name}.tmp"
            temp_parts.append(part_path)
            sha = await _fetch_sha256(client, f"{base_url}/{part_name}.sha256", part_name)
            n = await _download_file(client, f"{base_url}/{part_name}", part_path, part_name, offset, total_size)
            offset += n
            total_downloaded += n
            if sha:
                _verify_sha256(part_path, sha, part_name)

        # Fetch sha256 of the fully assembled archive (optional)
        assembled_sha = await _fetch_sha256(client, f"{base_url}/{assembled_name}.sha256", assembled_name)

        # Join parts
        progress.update_progress(PROGRESS_KEY, current=offset, total=total_size,
                                  filename="Assembling CUDA libraries...", status="downloading")
        with open(assembled_path, "wb") as out:
            for part_path in temp_parts:
                with open(part_path, "rb") as inp:
                    while chunk := inp.read(4 * 1024 * 1024):
                        out.write(chunk)
        logger.info("Parts joined into %s", assembled_path)

        # Verify assembled file
        if assembled_sha:
            _verify_sha256(assembled_path, assembled_sha, assembled_name)

        # Extract
        progress.update_progress(PROGRESS_KEY, current=offset, total=total_size,
                                  filename="Extracting CUDA libraries...", status="downloading")
        with tarfile.open(assembled_path, "r:gz") as tar:
            if sys.version_info >= (3, 12):
                tar.extractall(path=dest_dir, filter="data")
            else:
                tar.extractall(path=dest_dir)
        logger.info("CUDA libraries extracted to %s", dest_dir)

    finally:
        for p in temp_parts:
            if p.exists():
                p.unlink()
        if assembled_path.exists():
            assembled_path.unlink()

    return total_downloaded


async def download_cuda_binary(version: Optional[str] = None):
    """Download the CUDA backend (server core + CUDA libs if needed).

    Downloads clonvoice-server-cuda.tar.gz (single file) and the split
    cuda-libs archives (part00 + part01), extracts everything into
    {data_dir}/backends/cuda/, and writes the cuda-libs.json manifest.

    Args:
        version: Release tag (e.g. "v0.3.5-dv-dv"). If None, resolved automatically
                 via the GitHub API.
    """
    import httpx

    progress = get_progress_manager()
    cuda_dir = get_cuda_dir()

    try:
        async with httpx.AsyncClient(follow_redirects=True, timeout=60.0) as client:
            if version is None:
                version = await _resolve_cuda_release_tag(client)

            need_server = _needs_server_download(version)
            need_libs = _needs_cuda_libs_download()

            if not need_server and not need_libs:
                logger.info("CUDA backend is up to date, nothing to download")
                progress.mark_complete(PROGRESS_KEY)
                return

            logger.info(
                f"Starting CUDA download for {version} "
                f"(server={'yes' if need_server else 'cached'}, "
                f"libs={'yes' if need_libs else 'cached'})"
            )

            base_url = f"{GITHUB_RELEASES_URL}/{version}"
            libs_assembled = f"cuda-libs-{CUDA_LIBS_VERSION}.tar.gz"

            # Estimate total size
            total_size = 0
            for asset in ([SERVER_ARCHIVE] if need_server else []) + (CUDA_LIBS_PARTS if need_libs else []):
                try:
                    head = await client.head(f"{base_url}/{asset}")
                    total_size += int(head.headers.get("content-length", 0))
                except Exception:
                    pass
            logger.info(f"Estimated download: {total_size / 1024 / 1024:.1f} MB")

            offset = 0

            # 1 — Server binary
            if need_server:
                server_sha = await _fetch_sha256(client, f"{base_url}/{SERVER_ARCHIVE}.sha256", "CUDA server")
                server_path = cuda_dir / f".{SERVER_ARCHIVE}.tmp"
                try:
                    n = await _download_file(client, f"{base_url}/{SERVER_ARCHIVE}", server_path,
                                             "CUDA server", offset, total_size)
                    offset += n
                    if server_sha:
                        _verify_sha256(server_path, server_sha, "CUDA server")

                    progress.update_progress(PROGRESS_KEY, current=offset, total=total_size,
                                             filename="Extracting CUDA server...", status="downloading")
                    with tarfile.open(server_path, "r:gz") as tar:
                        if sys.version_info >= (3, 12):
                            tar.extractall(path=cuda_dir, filter="data")
                        else:
                            tar.extractall(path=cuda_dir)

                    # Verify the server binary was actually extracted.
                    # get_cuda_binary_path() also scans one level of subdirectories
                    # in case the archive had a top-level directory wrapper.
                    exe_path = get_cuda_binary_path()
                    if exe_path is None:
                        try:
                            contents = sorted(f.name for f in cuda_dir.iterdir())
                        except Exception:
                            contents = ["<unreadable>"]
                        raise RuntimeError(
                            f"CUDA server binary '{get_cuda_exe_name()}' not found in "
                            f"{cuda_dir} after extraction. "
                            f"Extracted contents: {contents}"
                        )
                    logger.info("CUDA server binary extracted to %s", exe_path)
                    if sys.platform != "win32":
                        exe_path.chmod(0o755)
                finally:
                    if server_path.exists():
                        server_path.unlink()

            # 2 — CUDA libraries (split parts)
            if need_libs:
                await _download_and_join_parts(
                    client,
                    base_url=base_url,
                    parts=CUDA_LIBS_PARTS,
                    assembled_name=libs_assembled,
                    dest_dir=cuda_dir,
                    progress_offset=offset,
                    total_size=total_size,
                )
                manifest = {"version": CUDA_LIBS_VERSION}
                get_cuda_libs_manifest_path().write_text(json.dumps(manifest, indent=2) + "\n")

    except Exception as e:
        logger.error(f"CUDA backend download failed: {e}")
        progress.mark_error(PROGRESS_KEY, str(e))
        raise

    logger.info(f"CUDA backend ready at {cuda_dir}")
    progress.mark_complete(PROGRESS_KEY)


def get_cuda_binary_version() -> Optional[str]:
    """Get the version of the installed CUDA binary, or None if not installed."""
    import subprocess

    cuda_path = get_cuda_binary_path()
    if not cuda_path:
        return None
    try:
        result = subprocess.run(
            [str(cuda_path), "--version"],
            capture_output=True,
            text=True,
            timeout=30,
            cwd=str(cuda_path.parent),  # Run from the onedir directory
        )
        # Output format: "voicebox-server 0.3.0"
        for line in result.stdout.strip().splitlines():
            if "voicebox-server" in line:
                return line.split()[-1]
    except Exception as e:
        logger.warning(f"Could not get CUDA binary version: {e}")
    return None


async def check_and_update_cuda_binary():
    """Check if the CUDA binary is outdated and auto-download if so.

    Called on server startup. Checks both server version and CUDA libs
    version. Downloads only what's needed.
    """
    cuda_path = get_cuda_binary_path()
    if not cuda_path:
        return  # No CUDA binary installed, nothing to update

    need_server = _needs_server_download()
    need_libs = _needs_cuda_libs_download()

    if not need_server and not need_libs:
        logger.info(f"CUDA binary is up to date (server={CUDA_UPSTREAM_RELEASE}, libs={get_installed_cuda_libs_version()})")
        return

    reasons = []
    if need_server:
        cuda_version = get_cuda_binary_version()
        upstream = CUDA_UPSTREAM_RELEASE.lstrip("v")
        reasons.append(f"server v{cuda_version} != {CUDA_UPSTREAM_RELEASE} (upstream)")
    if need_libs:
        installed_libs = get_installed_cuda_libs_version()
        reasons.append(f"libs {installed_libs} != {CUDA_LIBS_VERSION}")

    logger.info(f"CUDA backend needs update ({', '.join(reasons)}). Auto-downloading...")

    try:
        await download_cuda_binary()
    except Exception as e:
        logger.error(f"Auto-update of CUDA binary failed: {e}")


async def delete_cuda_binary() -> bool:
    """Delete the downloaded CUDA backend directory. Returns True if deleted."""
    import shutil

    cuda_dir = get_cuda_dir()
    if cuda_dir.exists() and any(cuda_dir.iterdir()):
        shutil.rmtree(cuda_dir)
        logger.info(f"Deleted CUDA backend directory: {cuda_dir}")
        return True
    return False
