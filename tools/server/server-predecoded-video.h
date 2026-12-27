#pragma once

// Pre-decoded video frames (--allow-predecoded-video).
//
// A trusted local helper decodes the video in a separate sandbox and sends the frames as an
// internal-only chat content part:
//
//   { "type": "ide_video_frames", "clip_id": "<id>", "fps": <float>, "frames": ["data:image/jpeg;base64,...", ...] }
//
// The server validates the part, packs it into a buffer keyed with a per-process secret and hands
// that buffer to mtmd's video helper through a mtmd_helper_video_decoder. The helper then does
// frame selection, temporal pairing, timestamps and model templates exactly as for a decoded file.
// The decoder never rescales: a clip whose frames are not the size the model samples is refused.

#include "json.h"
#include "mtmd.h"
#include "mtmd-helper.h"

#include <cstdint>
#include <string>
#include <vector>

// limits of one ide_video_frames part
constexpr size_t   PREDECODED_VIDEO_MAX_FRAMES       = 768;
constexpr size_t   PREDECODED_VIDEO_MAX_FRAME_BYTES  = 640 * 1024;       // one decoded JPEG
constexpr size_t   PREDECODED_VIDEO_MAX_TOTAL_BYTES  = 32 * 1024 * 1024; // all decoded JPEGs of a clip
constexpr uint32_t PREDECODED_VIDEO_MAX_EDGE         = 4096;
constexpr double   PREDECODED_VIDEO_MAX_FPS          = 240.0;
constexpr size_t   PREDECODED_VIDEO_MAX_CLIP_ID      = 128;

// true if every address is 127.0.0.1, ::1 or localhost
bool predecoded_video_hosts_are_loopback(const std::vector<std::string> & hostnames);

// the decoder to pass to server_context::set_video_decoder(); read_audio is NULL
const mtmd_helper_video_decoder * predecoded_video_decoder();

// validate an ide_video_frames part and pack it for the decoder
// throws std::invalid_argument (HTTP 400) on any violation
std::vector<uint8_t> predecoded_video_pack(const common_json & part);

// for a packed clip, refuse (std::invalid_argument) if the model would resample or rescale it;
// a buffer that is not a packed clip is left alone
void predecoded_video_check(const mtmd_context * mctx, const std::vector<uint8_t> & buf);
