# Copyright (c) 2026 Computer Vision for Intelligent Mobility Systems.
# SPDX-License-Identifier: MIT

"""GT-only context frames around every chunk of a split real-vehicle recording.

The real-vehicle recordings were cut into short chunks (train / val / test) before the planning
pkl was made, so the frames right after (or before) a chunk exist in the raw recording but not in
the chunk. `create_working-planning_realvehicle.py --full_sequence_dir ...` stores them in the pkl as

    {'infos': [real frames], 'ext_infos': {folder: {'pre': [...], 'post': [...]}}, 'meta': {...}}

  * 'pre'  : frames before the chunk, nearest first (frame_idx -1, -2, ...)
  * 'post' : frames after the chunk, in time order   (frame_idx n, n+1, ...)

They only carry ego pose + annotated objects (no images) and are expressed in the chunk's own world
frame, so they can be used like any neighbouring frame for ground-truth lookups (future / past
trajectories of the ego and of the agents), but are never returned as samples.
"""


class ContextFramesMixin:
    ext_infos = {}            # folder -> {'pre': [...], 'post': [...]}; filled by _split_context
    use_ext_frames = True     # False: behave exactly like a pkl without context frames
    _folder_len = None

    def _split_context(self, data):
        """Accepts the legacy list pkl or the dict pkl; returns the list of real frames."""
        if isinstance(data, dict) and 'infos' in data:
            self.ext_infos = data.get('ext_infos', {})
            return data['infos']
        return data

    def neighbor_info(self, idx, off, use_ext=True):
        """Info dict of the frame `off` frames away from real frame `idx` in the same chunk,
        or None if it does not exist (chunk border without context, or context disabled)."""
        cur = self.data_infos[idx]
        if off == 0:
            return cur
        j = idx + off
        if 0 <= j < len(self.data_infos) and self.data_infos[j]['folder'] == cur['folder']:
            return self.data_infos[j]
        if not (use_ext and self.use_ext_frames):
            return None
        ext = self.ext_infos.get(cur['folder'])
        if not ext:
            return None
        if self._folder_len is None:
            self._folder_len = {}
            for info in self.data_infos:
                self._folder_len[info['folder']] = self._folder_len.get(info['folder'], 0) + 1
        f = cur['frame_idx'] + off
        n = self._folder_len[cur['folder']]
        if f < 0:
            lst, k = ext['pre'], -f - 1
        elif f >= n:
            lst, k = ext['post'], f - n
        else:
            return None
        return lst[k] if k < len(lst) else None
