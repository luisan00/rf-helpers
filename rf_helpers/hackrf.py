# SPDX-FileCopyrightText: 2026 Luis A. Ruiz <luisan00@hotmail.com>
# SPDX-License-Identifier: LGPL-2.1-only
"""Raw recordings of hackrf_transfer described as SigMF recordings.

hackrf_transfer -r writes interleaved signed 8-bit I/Q samples with no header. A metadata
file is written next to the raw file, which becomes a SigMF Non-Conforming Dataset
(core:dataset names it), so nothing is copied. The HackRF does not tell when it loses
samples, so the recording is marked as unchecked.
"""

from __future__ import annotations

import os

from .sigmf import (DATA_EXT, INTEGRITY_UNCHECKED, META_EXT, SigMFError, new_meta,
                    write_meta)


def import_raw(iq_path: str, sample_rate: float, frequency: float, *,
               datetime: str | None = None, description: str | None = None,
               hw: str = "HackRF", force: bool = False) -> str:
    """Write the metadata of a hackrf_transfer file and return its path.

    The metadata file takes the name of the raw file with its extension replaced by
    .sigmf-meta and lives in the same folder, as the format requires.
    """
    iq_path = os.path.abspath(iq_path)
    folder, name = os.path.split(iq_path)
    if name.endswith(DATA_EXT) or name.endswith(META_EXT):
        raise SigMFError("%s is already part of a SigMF recording" % name)
    if not os.path.isfile(iq_path):
        raise SigMFError("%s not found" % iq_path)
    if os.path.getsize(iq_path) % 2:
        raise SigMFError("%s has an odd size, it is not interleaved 8-bit I/Q" % name)
    meta_path = os.path.join(folder, os.path.splitext(name)[0] + META_EXT)
    if os.path.exists(meta_path) and not force:
        raise FileExistsError("%s exists (use force to replace it)" % meta_path)
    meta = new_meta("ci8", sample_rate, frequency=frequency, datetime=datetime, hw=hw,
                    recorder="hackrf_transfer", description=description, dataset=name,
                    integrity=INTEGRITY_UNCHECKED)
    write_meta(meta_path, meta)
    return meta_path
