#include "server-predecoded-video.h"

#include "log.h"
#include "wuffs/wuffs-image.h"

#include <array>
#include <cctype>
#include <cmath>
#include <cstring>
#include <limits>
#include <memory>
#include <random>
#include <stdexcept>

static_assert((uint64_t) PREDECODED_VIDEO_MAX_EDGE * PREDECODED_VIDEO_MAX_EDGE * 4 < (uint64_t) std::numeric_limits<int>::max(),
              "a decoded frame must fit Wuffs RGBA/RGB buffer sizes");

// packed clip: magic, key, fps (f64), width, height, n_frames (u32), then n_frames x { u32 len, len bytes }
static constexpr char   PACK_MAGIC[8] = {'I', 'D', 'E', 'V', 'F', 'R', 'M', '1'};
static constexpr size_t PACK_KEY_LEN  = 32;
static constexpr size_t PACK_HDR_LEN  = sizeof(PACK_MAGIC) + PACK_KEY_LEN + sizeof(double) + 3 * sizeof(uint32_t);

static const std::array<uint8_t, PACK_KEY_LEN> & pack_key() {
    // only this process can build a buffer the decoder opens, so a raw video or image part never reaches it
    static const std::array<uint8_t, PACK_KEY_LEN> key = [] {
        std::array<uint8_t, PACK_KEY_LEN> k;
        std::random_device rd;
        for (auto & b : k) {
            b = (uint8_t) rd();
        }
        return k;
    }();
    return key;
}

struct packed_clip {
    double   fps    = 0.0;
    uint32_t width  = 0;
    uint32_t height = 0;
    std::vector<std::pair<size_t, size_t>> frames; // offset, length
};

template <typename T>
static void put(std::vector<uint8_t> & out, T v) {
    const size_t at = out.size();
    out.resize(at + sizeof(T));
    memcpy(out.data() + at, &v, sizeof(T));
}

template <typename T>
static bool take(const uint8_t * buf, size_t len, size_t & pos, T & v) {
    if (len - pos < sizeof(T)) {
        return false;
    }
    memcpy(&v, buf + pos, sizeof(T));
    pos += sizeof(T);
    return true;
}

static bool parse_packed(const uint8_t * buf, size_t len, packed_clip & out) {
    if (!buf || len < PACK_HDR_LEN || memcmp(buf, PACK_MAGIC, sizeof(PACK_MAGIC)) != 0 ||
            memcmp(buf + sizeof(PACK_MAGIC), pack_key().data(), PACK_KEY_LEN) != 0) {
        return false;
    }
    size_t pos = sizeof(PACK_MAGIC) + PACK_KEY_LEN;
    uint32_t n = 0;
    if (!take(buf, len, pos, out.fps) || !take(buf, len, pos, out.width) || !take(buf, len, pos, out.height) ||
            !take(buf, len, pos, n)) {
        return false;
    }
    if (!std::isfinite(out.fps) || out.fps <= 0.0 || out.fps > PREDECODED_VIDEO_MAX_FPS ||
            out.width == 0 || out.height == 0 || out.width > PREDECODED_VIDEO_MAX_EDGE || out.height > PREDECODED_VIDEO_MAX_EDGE ||
            n == 0 || n > PREDECODED_VIDEO_MAX_FRAMES) {
        return false;
    }
    out.frames.clear();
    out.frames.reserve(n);
    for (uint32_t i = 0; i < n; i++) {
        uint32_t flen = 0;
        if (!take(buf, len, pos, flen) || flen == 0 || flen > PREDECODED_VIDEO_MAX_FRAME_BYTES || len - pos < flen) {
            return false;
        }
        out.frames.emplace_back(pos, flen);
        pos += flen;
    }
    return pos == len;
}

//
// decoder
//

struct predecoded_state {
    std::vector<uint8_t> data;
    packed_clip          clip;
    size_t               next = 0;
};

static void * dec_open(void * /*user_data*/, const char * /*path*/, const unsigned char * buf, size_t len,
                       mtmd_helper_video_stream_info * info) {
    packed_clip clip;
    if (!parse_packed(buf, len, clip)) {
        return nullptr;
    }
    auto st  = std::make_unique<predecoded_state>();
    st->data.assign(buf, buf + len);
    st->clip = std::move(clip);

    info->width         = st->clip.width;
    info->height        = st->clip.height;
    info->fps           = (float) st->clip.fps;
    info->n_frames      = (int32_t) st->clip.frames.size();
    info->duration      = (float) ((double) st->clip.frames.size() / st->clip.fps);
    info->stored_width  = st->clip.width;
    info->stored_height = st->clip.height;
    return st.release();
}

static bool dec_start(void * state, uint32_t width, uint32_t height, float /*fps*/, bool * fps_picked) {
    auto * st = static_cast<predecoded_state *>(state);
    *fps_picked = false; // the helper picks frames by index
    if (width != st->clip.width || height != st->clip.height) {
        LOG_ERR("%s: refusing to rescale pre-decoded frames from %ux%u to %ux%u\n",
                __func__, st->clip.width, st->clip.height, width, height);
        return false;
    }
    return true;
}

static bool dec_read_frame(void * state, unsigned char * rgb, uint32_t width, uint32_t height) {
    auto * st = static_cast<predecoded_state *>(state);
    if (st->next >= st->clip.frames.size() || width != st->clip.width || height != st->clip.height) {
        return false;
    }
    const auto [off, flen] = st->clip.frames[st->next++];
    if (!rgb) {
        return true;
    }
    const unsigned char * jpg = st->data.data() + off;
    if (flen < 4 || jpg[0] != 0xFF || jpg[1] != 0xD8 || jpg[2] != 0xFF) {
        return false;
    }
    int nx = 0, ny = 0;
    if (!wuffs_image_info_from_memory(jpg, flen, &nx, &ny) || (uint32_t) nx != width || (uint32_t) ny != height) {
        return false;
    }
    unsigned char * px = wuffs_image_load_rgb_from_memory(jpg, flen, &nx, &ny);
    if (!px) {
        return false;
    }
    const bool ok = (uint32_t) nx == width && (uint32_t) ny == height;
    if (ok) {
        memcpy(rgb, px, (size_t) width * height * 3);
    }
    wuffs_image_free(px);
    return ok;
}

static void dec_close(void * state) {
    delete static_cast<predecoded_state *>(state);
}

static const mtmd_helper_video_decoder PREDECODED_DECODER = {
    /* open       */ dec_open,
    /* start      */ dec_start,
    /* read_frame */ dec_read_frame,
    /* read_audio */ nullptr,
    /* close      */ dec_close,
    /* user_data  */ nullptr,
};

const mtmd_helper_video_decoder * predecoded_video_decoder() {
    return &PREDECODED_DECODER;
}

bool predecoded_video_hosts_are_loopback(const std::vector<std::string> & hostnames) {
    if (hostnames.empty()) {
        return false;
    }
    for (const auto & h : hostnames) {
        if (h != "127.0.0.1" && h != "::1" && h != "localhost") {
            return false;
        }
    }
    return true;
}

//
// ide_video_frames part
//

static const char JPEG_DATA_URI_PREFIX[] = "data:image/jpeg;base64,";

[[noreturn]] static void reject(const std::string & msg) {
    throw std::invalid_argument("ide_video_frames: " + msg);
}

static int b64_value(unsigned char c) {
    if (c >= 'A' && c <= 'Z') return c - 'A';
    if (c >= 'a' && c <= 'z') return c - 'a' + 26;
    if (c >= '0' && c <= '9') return c - '0' + 52;
    if (c == '+') return 62;
    if (c == '/') return 63;
    return -1;
}

// strict RFC 4648 base64: padded, no whitespace, no other characters; appends to out
static bool b64_decode_strict(const char * s, size_t n, std::vector<uint8_t> & out) {
    if (n == 0 || n % 4 != 0) {
        return false;
    }
    const size_t pad = s[n - 1] == '=' ? (s[n - 2] == '=' ? 2 : 1) : 0;
    for (size_t i = 0; i < n; i += 4) {
        const bool last = i + 4 == n;
        int v[4];
        for (size_t j = 0; j < 4; j++) {
            const bool is_pad = last && j >= 4 - pad;
            v[j] = is_pad ? 0 : b64_value((unsigned char) s[i + j]);
            if (v[j] < 0) {
                return false;
            }
        }
        const uint32_t triple = (uint32_t) v[0] << 18 | (uint32_t) v[1] << 12 | (uint32_t) v[2] << 6 | (uint32_t) v[3];
        out.push_back((uint8_t) (triple >> 16));
        if (!last || pad < 2) out.push_back((uint8_t) (triple >> 8));
        if (!last || pad < 1) out.push_back((uint8_t) triple);
    }
    return true;
}

static bool clip_id_valid(const std::string & id) {
    if (id.empty() || id.size() > PREDECODED_VIDEO_MAX_CLIP_ID) {
        return false;
    }
    for (unsigned char c : id) {
        if (!(std::isalnum(c) || c == '-' || c == '_' || c == '.' || c == ':')) {
            return false;
        }
    }
    return true;
}

std::vector<uint8_t> predecoded_video_pack(const common_json & part) {
    if (!part.is_object()) {
        reject("the part must be an object");
    }
    for (const auto & [key, val] : part.items()) {
        if (key != "type" && key != "clip_id" && key != "fps" && key != "frames") {
            reject("unknown field \"" + key + "\"");
        }
    }
    if (!part.contains("clip_id") || !part.at("clip_id").is_string()) {
        reject("\"clip_id\" must be a string");
    }
    const std::string clip_id = part.at("clip_id").get<std::string>();
    if (!clip_id_valid(clip_id)) {
        reject("\"clip_id\" must be 1 to 128 characters of [A-Za-z0-9._:-]");
    }
    if (!part.contains("fps") || !part.at("fps").is_number()) {
        reject("\"fps\" must be a number");
    }
    const double fps = part.at("fps").get<double>();
    if (!std::isfinite(fps) || fps <= 0.0 || fps > PREDECODED_VIDEO_MAX_FPS) {
        reject("\"fps\" must be finite, > 0 and <= 240");
    }
    if (!part.contains("frames") || !part.at("frames").is_array()) {
        reject("\"frames\" must be an array");
    }
    const common_json & frames = part.at("frames");
    const size_t n = frames.size();
    if (n < 1 || n > PREDECODED_VIDEO_MAX_FRAMES) {
        reject("\"frames\" must hold 1 to 768 frames");
    }

    // ceil(MAX_FRAME_BYTES / 3) * 4 base64 characters
    const size_t max_b64 = (PREDECODED_VIDEO_MAX_FRAME_BYTES + 2) / 3 * 4;
    const size_t prefix  = sizeof(JPEG_DATA_URI_PREFIX) - 1;

    std::vector<uint8_t> out;
    out.insert(out.end(), PACK_MAGIC, PACK_MAGIC + sizeof(PACK_MAGIC));
    out.insert(out.end(), pack_key().begin(), pack_key().end());
    put(out, fps);
    const size_t dims_at = out.size();
    put(out, (uint32_t) 0);
    put(out, (uint32_t) 0);
    put(out, (uint32_t) n);

    uint32_t width = 0, height = 0;
    size_t   total = 0;
    for (size_t i = 0; i < n; i++) {
        const std::string where = "frame " + std::to_string(i) + ": ";
        const common_json & f = frames.at(i);
        if (!f.is_string()) {
            reject(where + "must be a data:image/jpeg;base64 URI");
        }
        const std::string uri = f.get<std::string>();
        if (uri.size() <= prefix || uri.compare(0, prefix, JPEG_DATA_URI_PREFIX) != 0) {
            reject(where + "must be a data:image/jpeg;base64 URI");
        }
        const size_t b64_len = uri.size() - prefix;
        if (b64_len > max_b64) {
            reject(where + "is larger than 640 KiB");
        }

        const size_t len_at = out.size();
        put(out, (uint32_t) 0);
        const size_t data_at = out.size();
        if (!b64_decode_strict(uri.data() + prefix, b64_len, out)) {
            reject(where + "is not valid base64");
        }
        const size_t flen = out.size() - data_at;
        if (flen > PREDECODED_VIDEO_MAX_FRAME_BYTES) {
            reject(where + "is larger than 640 KiB");
        }
        total += flen;
        if (total > PREDECODED_VIDEO_MAX_TOTAL_BYTES) {
            reject("the frames are larger than 32 MiB in total");
        }
        const uint32_t flen32 = (uint32_t) flen;
        memcpy(out.data() + len_at, &flen32, sizeof(flen32));

        const uint8_t * jpg = out.data() + data_at;
        if (flen < 4 || jpg[0] != 0xFF || jpg[1] != 0xD8 || jpg[2] != 0xFF) {
            reject(where + "is not a JPEG");
        }
        int nx = 0, ny = 0;
        if (!wuffs_image_info_from_memory(jpg, flen, &nx, &ny) || nx <= 0 || ny <= 0) {
            reject(where + "is not a readable JPEG");
        }
        if ((uint32_t) nx > PREDECODED_VIDEO_MAX_EDGE || (uint32_t) ny > PREDECODED_VIDEO_MAX_EDGE) {
            reject(where + "is larger than 4096 px on an edge");
        }
        if (i == 0) {
            width  = (uint32_t) nx;
            height = (uint32_t) ny;
        } else if ((uint32_t) nx != width || (uint32_t) ny != height) {
            reject(where + std::to_string(nx) + "x" + std::to_string(ny) + " differs from frame 0 (" +
                   std::to_string(width) + "x" + std::to_string(height) + "); every frame of a clip must be the same size");
        }
        // decode once here, so a corrupt frame is a 400 now instead of a short video later
        int dx = 0, dy = 0;
        unsigned char * px = wuffs_image_load_rgb_from_memory(jpg, flen, &dx, &dy);
        const bool decoded = px != nullptr && dx == nx && dy == ny;
        wuffs_image_free(px);
        if (!decoded) {
            reject(where + "failed to decode JPEG");
        }
    }
    memcpy(out.data() + dims_at, &width, sizeof(width));
    memcpy(out.data() + dims_at + sizeof(width), &height, sizeof(height));
    LOG_INF("%s: clip %s: %zu frames %ux%u at %.3f fps, %zu bytes\n", __func__, clip_id.c_str(), n, width, height, fps, total);
    return out;
}

void predecoded_video_check(const mtmd_context * mctx, const std::vector<uint8_t> & buf) {
    packed_clip clip;
    if (!parse_packed(buf.data(), buf.size(), clip)) {
        return;
    }
    if (!mctx) {
        reject("the model has no vision projector");
    }
    const int32_t n = (int32_t) clip.frames.size();
    const mtmd_video_config cfg = mtmd_get_video_config(mctx, (int32_t) clip.width, (int32_t) clip.height, n, (float) clip.fps);
    if (cfg.n_frames > 0 && cfg.n_frames != n) {
        reject("the model samples " + std::to_string(cfg.n_frames) + " of the " + std::to_string(n) +
               " frames at its own frame rate; send frames at the model's rate (2 fps for Qwen-VL)");
    }
    if (cfg.frame_width > 0 && cfg.frame_height > 0 &&
            ((uint32_t) cfg.frame_width != clip.width || (uint32_t) cfg.frame_height != clip.height)) {
        reject("the model samples this clip at " + std::to_string(cfg.frame_width) + "x" + std::to_string(cfg.frame_height) +
               ", the frames are " + std::to_string(clip.width) + "x" + std::to_string(clip.height) +
               "; frames must already be the size the model samples (a multiple of patch_size * n_merge, within its pixel budget)");
    }
}
