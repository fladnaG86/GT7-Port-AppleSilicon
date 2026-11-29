#include <optional>
#include "gpu/shader/program.h"

#include <algorithm>
#include <cstdlib>
#include <cstring>
#include <unordered_map>

#include "common/log.h"
#include "core/memory.h"

namespace Gpu::Shader {

using namespace Gcn;

namespace {

bool Readable(u64 addr, u64 size) {
    u64 start = 0, bytes = 0;
    Core::Memory::VmaType type{};
    return addr && Core::Memory::QueryRange(addr, &start, &bytes, &type) && addr + size <= start + bytes;
}

u64 HashCode(const std::vector<Inst>& insts, const u32* base, u64 seed) {
    // FNV-1a over the instruction words.
    u64 h = seed ^ 0xcbf29ce484222325ull;
    for (const Inst& i : insts) {
        for (u32 k = 0; k < i.size; ++k) {
            h ^= base[i.pc / 4 + k];
            h *= 0x100000001b3ull;
        }
    }
    return h;
}

bool IsSgpr(u16 code) {
    return code <= Operand::SgprMax;
}

// Tracks where each scalar register's value came from.
class Provenance {
public:
    explicit Provenance(u32 num_user_sgprs, Stage stage = Stage::Vertex, u32 compute_rsrc2 = 0) {
        for (u32 i = 0; i < num_user_sgprs && i < state.size(); ++i) {
            state[i] = {SgprSource::UserData, static_cast<u8>(i), 0};
        }
        // COMPUTE_PGM_RSRC2 TGID_X/Y/Z_EN: the group ids follow the user SGPRs.
        if (stage == Stage::Compute) {
            u32 k = num_user_sgprs;
            for (u32 c = 0; c < 3; ++c) {
                if ((compute_rsrc2 & (1u << (7 + c))) && k < state.size()) {
                    state[k++] = {SgprSource::GroupId, 0, c};
                }
            }
        }
    }

    using State = std::array<SgprSource, 108>;
    const State& All() const { return state; }
    void SetAll(const State& s) { state = s; }

    const SgprSource& Get(u32 reg) const {
        static const SgprSource unknown{};
        return reg < state.size() ? state[reg] : unknown;
    }

    void Clobber(u32 reg, u32 count = 1) {
        for (u32 k = 0; k < count; ++k) {
            if (reg + k < state.size()) {
                state[reg + k] = {};
            }
        }
    }

    void Step(const Inst& i) {
        switch (i.enc) {
        case Enc::SMRD: {
            const auto op = static_cast<Smrd>(i.op);
            u32 count = 0;
            bool buffer = false;
            switch (op) {
            case Smrd::S_LOAD_DWORD: count = 1; break;
            case Smrd::S_LOAD_DWORDX2: count = 2; break;
            case Smrd::S_LOAD_DWORDX4: count = 4; break;
            case Smrd::S_LOAD_DWORDX8: count = 8; break;
            case Smrd::S_LOAD_DWORDX16: count = 16; break;
            case Smrd::S_BUFFER_LOAD_DWORD: count = 1; buffer = true; break;
            case Smrd::S_BUFFER_LOAD_DWORDX2: count = 2; buffer = true; break;
            case Smrd::S_BUFFER_LOAD_DWORDX4: count = 4; buffer = true; break;
            case Smrd::S_BUFFER_LOAD_DWORDX8: count = 8; buffer = true; break;
            case Smrd::S_BUFFER_LOAD_DWORDX16: count = 16; buffer = true; break;
            default: return;
            }
            const SgprSource lo = Get(i.sbase);
            const SgprSource hi = Get(i.sbase + 1u);
            const bool base_is_ud = lo.kind == SgprSource::UserData &&
                                    hi.kind == SgprSource::UserData && hi.ud == lo.ud + 1;
            // Any other base (a pointer or V# loaded from memory) or a register
            // offset: the load as an expression the host evaluates per draw.
            // GT7's SH irradiance CS reads the T#s it stores to this way
            // (V# from a pointer, T# at V# + group * 0x90).
            const SgprSource off = i.imm ? SgprSource{SgprSource::Constant, 0, i.smrd_offset * 4}
                                         : Get(i.smrd_offset);
            const bool dynamic = DynamicLoads() && !(base_is_ud && i.imm) &&
                                 lo.kind != SgprSource::Unknown && hi.kind != SgprSource::Unknown &&
                                 off.kind != SgprSource::Unknown;
            for (u32 k = 0; k < count; ++k) {
                SgprSource s{};
                if (base_is_ud && i.imm) {
                    s.kind = buffer ? SgprSource::BufferLoad : SgprSource::PointerLoad;
                    s.ud = lo.ud;
                    s.offset = i.smrd_offset * 4 + k * 4;
                } else if (dynamic) {
                    SgprSource at{SgprSource::Computed};
                    at.expr = std::make_shared<const SgprExpr>(SgprExpr{
                        SgprExpr::Add, lo,
                        k ? Expr(SgprExpr::Add, off, {SgprSource::Constant, 0, k * 4}) : off});
                    s = Expr(buffer ? SgprExpr::LoadBuf : SgprExpr::LoadPtr, at, hi);
                }
                if (i.dst + k < state.size()) {
                    state[i.dst + k] = s;
                }
            }
            return;
        }
        case Enc::SOP1: {
            const auto op = static_cast<Sop1>(i.op);
            if (op == Sop1::S_MOV_B32 && IsSgpr(i.src[0])) {
                Set(i.dst, Get(i.src[0]));
                return;
            }
            if (op == Sop1::S_MOV_B64 && IsSgpr(i.src[0])) {
                const SgprSource a = Get(i.src[0]), b = Get(i.src[0] + 1u);
                Set(i.dst, a);
                Set(i.dst + 1u, b);
                return;
            }
            if (u32 v; op == Sop1::S_MOV_B32 && ImmediateOf(i, i.src[0], &v)) {
                Set(i.dst, {SgprSource::Constant, 0, v});
                return;
            }
            if (u32 v; op == Sop1::S_BREV_B32 && ImmediateOf(i, i.src[0], &v)) {
                u32 r = 0;
                for (u32 b = 0; b < 32; ++b) {
                    r |= ((v >> b) & 1u) << (31u - b);
                }
                Set(i.dst, {SgprSource::Constant, 0, r});
                return;
            }
            Clobber(i.dst, Width(i));
            return;
        }
        case Enc::SOP2:
            // A sampler built in the shader (GT7's fog) writes LOD masks this way.
            if (u32 a, b; static_cast<Sop2>(i.op) == Sop2::S_BFM_B32 &&
                          ImmediateOf(i, i.src[0], &a) && ImmediateOf(i, i.src[1], &b)) {
                Set(i.dst, {SgprSource::Constant, 0, ((1u << (a & 31u)) - 1u) << (b & 31u)});
                return;
            }
            if (u32 a, b; static_cast<Sop2>(i.op) == Sop2::S_LSHL_B32 &&
                          ImmediateOf(i, i.src[0], &a) && ImmediateOf(i, i.src[1], &b)) {
                Set(i.dst, {SgprSource::Constant, 0, a << (b & 31u)});
                return;
            }
            if (const auto op = ExprOp(static_cast<Sop2>(i.op))) {
                const SgprSource a = Source(i, i.src[0]), b = Source(i, i.src[1]);
                if (a.kind != SgprSource::Unknown && b.kind != SgprSource::Unknown) {
                    SgprSource s{SgprSource::Computed};
                    s.expr = std::make_shared<const SgprExpr>(SgprExpr{*op, a, b});
                    Set(i.dst, s);
                    return;
                }
            }
            Clobber(i.dst, Width(i));
            return;
        case Enc::SOPK:
            if (i.op >= static_cast<u16>(Sopk::S_CMPK_EQ_I32) && i.op <= static_cast<u16>(Sopk::S_CMPK_LE_U32)) {
                return; // compares write SCC only
            }
            if (static_cast<Sopk>(i.op) == Sopk::S_MOVK_I32) {
                Set(i.dst, {SgprSource::Constant, 0, static_cast<u32>(static_cast<s32>(i.simm16))});
                return;
            }
            Clobber(i.dst, 1);
            return;
        case Enc::VOPC:
        case Enc::VOP2:
        case Enc::VOP1:
        case Enc::VOP3:
            if (i.op < 256 || i.vop3) {
                if (i.sdst <= Operand::SgprMax) {
                    Clobber(i.sdst, 2);
                }
            }
            Clobber(kVccLo, 2); // VOPC and carries write it implicitly
            if (static_cast<Vop>(i.op) == Vop::V_READFIRSTLANE_B32 ||
                static_cast<Vop>(i.op) == Vop::V_READLANE_B32) {
                Clobber(i.dst);
            }
            return;
        default:
            return;
        }
    }

private:
    static constexpr u32 kVccLo = 106; // compilers use it as a scratch pair

    // DC_NO_DYN_LOADS=1: scalar loads from loaded bases / register offsets stay
    // unknown (as before 2026-11-07), for A/B.
    static bool DynamicLoads() {
        static const bool on = std::getenv("DC_NO_DYN_LOADS") == nullptr;
        return on;
    }
    static SgprSource Expr(SgprExpr::Op op, const SgprSource& a, const SgprSource& b) {
        SgprSource s{SgprSource::Computed};
        s.expr = std::make_shared<const SgprExpr>(SgprExpr{op, a, b});
        return s;
    }

    static std::optional<SgprExpr::Op> ExprOp(Sop2 op) {
        switch (op) {
        case Sop2::S_AND_B32: return SgprExpr::And;
        case Sop2::S_OR_B32: return SgprExpr::Or;
        case Sop2::S_ADD_I32:
        case Sop2::S_ADD_U32: return SgprExpr::Add;
        case Sop2::S_MUL_I32: return SgprExpr::Mul;
        case Sop2::S_BFE_U32: return SgprExpr::Bfe;
        case Sop2::S_LSHL_B32: return SgprExpr::Lshl;
        case Sop2::S_LSHR_B32: return SgprExpr::Lshr;
        default: return std::nullopt;
        }
    }

    SgprSource Source(const Inst& i, u16 code) const {
        if (u32 v; ImmediateOf(i, code, &v)) {
            return {SgprSource::Constant, 0, v};
        }
        return code < state.size() ? state[code] : SgprSource{};
    }

    // An integer inline constant (128..192 = 0..64, 193..208 = -1..-16) or literal.
    static bool ImmediateOf(const Inst& i, u16 code, u32* value) {
        if (code == Operand::Literal) {
            *value = i.literal;
        } else if (code >= 128 && code <= 192) {
            *value = code - 128u;
        } else if (code >= 193 && code <= 208) {
            *value = static_cast<u32>(192 - static_cast<s32>(code));
        } else {
            return false;
        }
        return true;
    }

    // Scalar registers an SALU instruction writes: two for the 64-bit forms.
    static u32 Width(const Inst& i) {
        const char* n = OpName(i.enc, i.op);
        return n && std::strstr(n, "64") ? 2 : 1;
    }

    void Set(u32 reg, const SgprSource& s) {
        if (reg < state.size()) {
            state[reg] = s;
        }
    }

    std::array<SgprSource, 108> state{}; // s0-s103, then two reserved, vcc_lo, vcc_hi
};

// Calls f(first, count) for the SGPRs an instruction writes, as
// Provenance::Step sees writes.
template <typename F>
void ForEachSgprWrite(const Inst& i, F f) {
    auto width = [](const Inst& in) {
        const char* name = OpName(in.enc, in.op);
        return name && std::strstr(name, "64") ? 2u : 1u;
    };
    switch (i.enc) {
    case Enc::SMRD: {
        const auto op = static_cast<Smrd>(i.op);
        const u32 count = op == Smrd::S_LOAD_DWORD || op == Smrd::S_BUFFER_LOAD_DWORD       ? 1
                          : op == Smrd::S_LOAD_DWORDX4 || op == Smrd::S_BUFFER_LOAD_DWORDX4 ? 4
                          : op == Smrd::S_LOAD_DWORDX8 || op == Smrd::S_BUFFER_LOAD_DWORDX8 ? 8
                          : op == Smrd::S_LOAD_DWORDX16 || op == Smrd::S_BUFFER_LOAD_DWORDX16 ? 16
                                                                                                : 2;
        f(i.dst, count);
        break;
    }
    case Enc::SOP1:
    case Enc::SOP2:
        f(i.dst, width(i));
        break;
    case Enc::SOPK:
        if (i.op < static_cast<u16>(Sopk::S_CMPK_EQ_I32) || i.op > static_cast<u16>(Sopk::S_CMPK_LE_U32)) {
            f(i.dst, 1);
        }
        break;
    case Enc::VOPC:
    case Enc::VOP2:
    case Enc::VOP1:
    case Enc::VOP3:
        if ((i.op < 256 || i.vop3) && i.sdst <= Operand::SgprMax) {
            f(i.sdst, 2);
        }
        if (static_cast<Vop>(i.op) == Vop::V_READFIRSTLANE_B32 || static_cast<Vop>(i.op) == Vop::V_READLANE_B32) {
            f(i.dst, 1);
        }
        break;
    default:
        break;
    }
}

// Which SGPRs hold a value whose provenance, as tracked in program order,
// is the value on every path. Without loops, the last write before a read
// (in program order) reaches it on every path when it dominates the read:
// each branch region (the instructions a forward branch can skip) holding
// the write also holds the read. The write's own sources must have been
// exact. With loops, reaching definitions over the basic blocks: a read is
// exact when the only write reaching it is the last one before it in
// program order (whose provenance is the one tracked) and that write's
// sources were exact, or when only the value at entry reaches it.
class Exactness {
public:
    explicit Exactness(const std::vector<Inst>& code) : n(code.size()) {
        def.fill(-1);
        exact.fill(true);
        for (size_t k = 0; k < code.size(); ++k) {
            if (!IsBranch(code[k])) {
                continue;
            }
            const u32 target = BranchTarget(code[k]);
            if (target <= code[k].pc) {
                loops = true;
                continue;
            }
            size_t t = k + 1;
            while (t < code.size() && code[t].pc < target) {
                ++t;
            }
            regions.emplace_back(k, t); // instructions k+1 .. t-1 may be skipped
        }
        if (loops) {
            Reaching(code);
        }
    }

    // Reads from here on are at instruction `index`.
    void At(size_t index) { cur = static_cast<s64>(index); }

    bool Exact(u32 reg) const {
        if (reg >= exact.size()) {
            return false;
        }
        if (!loops) {
            return exact[reg] && Dominates(def[reg], cur);
        }
        // The write reaching `cur` within its block, else what enters it.
        const size_t b = block_of[cur];
        s32 v = in[b * kRegs + reg];
        for (size_t k = block_start[b]; k < size_t(cur); ++k) {
            if (writes_reg[k * kRegs + reg]) {
                v = s32(k);
            }
        }
        if (v == kEntry) {
            return def[reg] < 0; // nothing written yet in program order either
        }
        return v >= 0 && v == def[reg] && src_exact[size_t(v)];
    }

    // Instruction `index` (the current one) writes its SGPRs; `sources_exact`:
    // the registers its provenance came from were exact.
    void Step(const Inst& i, bool sources_exact) {
        if (loops) {
            src_exact[size_t(cur)] = sources_exact;
        }
        ForEachSgprWrite(i, [&](u32 reg, u32 count) {
            for (u32 r = reg; r < reg + count && r < exact.size(); ++r) {
                exact[r] = sources_exact;
                def[r] = cur;
            }
        });
    }

private:
    static constexpr u32 kRegs = 104;
    static constexpr s32 kNone = -3, kMany = -2, kEntry = -1; // else: the writing instruction

    static s32 Meet(s32 a, s32 b) {
        if (a == kNone) {
            return b;
        }
        if (b == kNone || a == b) {
            return a;
        }
        return kMany;
    }

    void Reaching(const std::vector<Inst>& code) {
        src_exact.assign(n, false);
        writes_reg.assign(n * kRegs, false);
        for (size_t k = 0; k < n; ++k) {
            ForEachSgprWrite(code[k], [&](u32 reg, u32 count) {
                for (u32 r = reg; r < reg + count && r < kRegs; ++r) {
                    writes_reg[k * kRegs + r] = true;
                }
            });
        }
        // Basic blocks: they start at 0, at branch targets and after branches.
        std::vector<bool> leader(n + 1, false);
        leader[0] = true;
        auto index_of = [&](u32 pc) { // inlined fetch code makes pcs non-monotonic
            for (size_t t = 0; t < n; ++t) {
                if (code[t].pc == pc) {
                    return t;
                }
            }
            return n;
        };
        for (size_t k = 0; k < n; ++k) {
            const bool end = code[k].enc == Enc::SOPP && static_cast<Sopp>(code[k].op) == Sopp::S_ENDPGM;
            if (IsBranch(code[k])) {
                leader[index_of(BranchTarget(code[k]))] = true;
            }
            if (IsBranch(code[k]) || end) {
                leader[k + 1] = true;
            }
        }
        block_of.assign(n, 0);
        for (size_t k = 0; k < n; ++k) {
            if (leader[k]) {
                block_start.push_back(k);
            }
            block_of[k] = block_start.size() - 1;
        }
        const size_t nb = block_start.size();
        std::vector<std::vector<size_t>> preds(nb);
        for (size_t b = 0; b < nb; ++b) {
            const size_t last = (b + 1 < nb ? block_start[b + 1] : n) - 1;
            const Inst& i = code[last];
            const bool end = i.enc == Enc::SOPP && static_cast<Sopp>(i.op) == Sopp::S_ENDPGM;
            const bool jump = IsBranch(i) && static_cast<Sopp>(i.op) == Sopp::S_BRANCH;
            if (IsBranch(i)) {
                const size_t t = index_of(BranchTarget(i));
                if (t < n) {
                    preds[block_of[t]].push_back(b);
                }
            }
            if (!end && !jump && last + 1 < n) {
                preds[b + 1].push_back(b);
            }
        }
        // Per block and register: the write(s) entering it.
        in.assign(nb * kRegs, kNone);
        std::vector<s32> out(nb * kRegs, kNone);
        for (u32 r = 0; r < kRegs; ++r) {
            in[r] = kEntry;
        }
        for (bool changed = true; changed;) {
            changed = false;
            for (size_t b = 0; b < nb; ++b) {
                const size_t end = b + 1 < nb ? block_start[b + 1] : n;
                for (u32 r = 0; r < kRegs; ++r) {
                    s32 v = b == 0 ? kEntry : kNone;
                    for (size_t p : preds[b]) {
                        v = Meet(v, out[p * kRegs + r]);
                    }
                    in[b * kRegs + r] = v;
                    for (size_t k = block_start[b]; k < end; ++k) {
                        if (writes_reg[k * kRegs + r]) {
                            v = s32(k);
                        }
                    }
                    if (out[b * kRegs + r] != v) {
                        out[b * kRegs + r] = v;
                        changed = true;
                    }
                }
            }
        }
    }

    bool Dominates(s64 d, s64 r) const {
        if (d < 0) {
            return true; // the value at entry
        }
        for (const auto& [k, t] : regions) {
            const bool in_d = s64(k) < d && d < s64(t);
            const bool in_r = s64(k) < r && r < s64(t);
            if (in_d && !in_r) {
                return false;
            }
        }
        return true;
    }

    size_t n;
    std::vector<std::pair<size_t, size_t>> regions;
    std::array<s64, 104> def{};
    std::array<bool, 104> exact{};
    s64 cur = 0;
    bool loops = false;
    // With loops (see Reaching).
    std::vector<size_t> block_start, block_of;
    std::vector<s32> in;           // block * kRegs + reg
    std::vector<bool> writes_reg;  // instruction * kRegs + reg
    std::vector<bool> src_exact;   // per instruction
};

// Whether the SGPRs an instruction's provenance result depends on are exact:
// a scalar load's base, a move's source. Other writes have no provenance.
bool SourcesExact(const Inst& i, const Exactness& exact) {
    if (i.enc == Enc::SMRD) {
        return exact.Exact(i.sbase) && exact.Exact(i.sbase + 1u);
    }
    if (i.enc == Enc::SOP1 && IsSgpr(i.src[0])) {
        const auto op = static_cast<Sop1>(i.op);
        if (op == Sop1::S_MOV_B32) {
            return exact.Exact(i.src[0]);
        }
        if (op == Sop1::S_MOV_B64) {
            return exact.Exact(i.src[0]) && exact.Exact(i.src[0] + 1u);
        }
    }
    return true;
}

// Records the base of a scalar or buffer memory instruction when its
// registers hold the same value wherever they are read.
void CollectLinearBase(Program& p, const Provenance& prov, const Exactness& exact, const Inst& i) {
    auto stable = [&](u32 reg, const SgprSource& s) {
        return exact.Exact(reg) && (s.kind == SgprSource::UserData || s.kind == SgprSource::PointerLoad);
    };
    // A V#'s num_records the shader writes itself: GT7 builds raw V#s over a
    // user-data pointer with num_records 0xffffffff (its range is then too big
    // for linear_mask, but it gets a window).
    auto stable_records = [&](u32 reg, const SgprSource& s) {
        return stable(reg, s) || (exact.Exact(reg) && s.kind == SgprSource::Constant);
    };
    // DC_NO_LINEAR_WINDOW: none of the bases above (their accesses walk).
    static const bool windows = std::getenv("DC_NO_LINEAR_WINDOW") == nullptr;
    LinearBase b;
    if (i.enc == Enc::SMRD) {
        const auto op = static_cast<Smrd>(i.op);
        if (op == Smrd::S_MEMTIME || op == Smrd::S_DCACHE_INV || op == Smrd::S_DCACHE_INV_VOL) {
            return;
        }
        const bool buffer = op >= Smrd::S_BUFFER_LOAD_DWORD;
        if (!i.imm && !buffer && !windows) {
            return; // a pointer plus a register offset has no known bound
        }
        const u32 count = op == Smrd::S_LOAD_DWORDX2 || op == Smrd::S_BUFFER_LOAD_DWORDX2   ? 2
                          : op == Smrd::S_LOAD_DWORDX4 || op == Smrd::S_BUFFER_LOAD_DWORDX4 ? 4
                          : op == Smrd::S_LOAD_DWORDX8 || op == Smrd::S_BUFFER_LOAD_DWORDX8 ? 8
                          : op == Smrd::S_LOAD_DWORDX16 || op == Smrd::S_BUFFER_LOAD_DWORDX16 ? 16
                                                                                                : 1;
        b.kind = buffer ? LinearBase::VBase : LinearBase::Pointer;
        const u32 words = i.imm || !buffer ? 2 : 3;
        for (u32 k = 0; k < words; ++k) {
            b.words[k] = prov.Get(i.sbase + k);
            const bool ok = k == 2 && windows ? stable_records(i.sbase + k, b.words[k])
                                              : stable(i.sbase + k, b.words[k]);
            if (!ok) {
                return;
            }
        }
        b.extent = i.smrd_offset * 4 + count * 4;
        if (!i.imm && !buffer) { // a pointer plus a register offset: no known bound
            b.window_only = true;
            b.extent = 0;
        } else if (!i.imm) { // register offset: bounded by num_records (the load checks it)
            b.kind = LinearBase::VBuffer;
            b.scalar = true;
            b.extent = count * 4;
        }
    } else if (i.enc == Enc::MUBUF || i.enc == Enc::MTBUF) {
        if (i.addr64 || i.lds) {
            return;
        }
        // Only inline non-negative constant soffsets have a known bound.
        const bool const_soffset = i.soffset >= 128 && i.soffset <= 192;
        if (!const_soffset && !windows) {
            return;
        }
        b.kind = LinearBase::VBuffer;
        for (u32 k = 0; k < 4; ++k) {
            b.words[k] = prov.Get(i.srsrc + k);
            const bool ok = k == 2 && windows ? stable_records(i.srsrc + k, b.words[k])
                                              : stable(i.srsrc + k, b.words[k]);
            if (k < 3 && !ok) {
                return;
            }
        }
        const u32 off = i.offset + (const_soffset ? i.soffset - 128u : 0u) + 16;
        if (!const_soffset) {
            b.window_only = true;
        } else if (i.idxen && i.offen) {
            b.unbounded = true;
        } else if (i.offen) {
            b.stride0 = true; // bounded by num_records only when the stride is 0
            b.extent = 16;
        } else {
            b.extent = off;
        }
    } else {
        return;
    }
    u32 slot = 0;
    for (; slot < p.linear_bases.size(); ++slot) {
        if (p.linear_bases[slot] == b) {
            break;
        }
    }
    if (slot == p.linear_bases.size()) {
        if (slot >= kMaxLinearBases) {
            return;
        }
        p.linear_bases.push_back(b);
    } else {
        LinearBase& e = p.linear_bases[slot];
        e.extent = std::max(e.extent, b.extent);
        e.stride0 |= b.stride0;
        e.unbounded |= b.unbounded;
        e.scalar &= b.scalar; // a vector access on the same V# needs the strided bound
        e.window_only |= b.window_only;
    }
    p.linear_base_by_pc.emplace_back(i.pc, slot);
}

// Reads other lanes of the wave (see Program::cross_lane).
bool CrossLane(const Inst& i) {
    switch (i.enc) {
    case Enc::DS: return static_cast<Ds>(i.op) == Ds::DS_SWIZZLE_B32;
    case Enc::SOP1: {
        const auto op = static_cast<Sop1>(i.op);
        return op == Sop1::S_BCNT1_I32_B64 || op == Sop1::S_FF1_I32_B64;
    }
    case Enc::VOP1:
    case Enc::VOP2:
    case Enc::VOP3: {
        const auto op = static_cast<Vop>(i.op);
        return op == Vop::V_READLANE_B32 || op == Vop::V_READFIRSTLANE_B32 || op == Vop::V_MBCNT_LO_U32_B32 ||
               op == Vop::V_MBCNT_HI_U32_B32;
    }
    default: return false;
    }
}

bool WritesExec(const Inst& i) {
    auto is_exec = [](u16 code) { return code == Operand::ExecLo || code == Operand::ExecHi; };
    switch (i.enc) {
    case Enc::SOP2:
    case Enc::SOPK:
        return is_exec(i.dst);
    case Enc::SOP1: {
        const auto op = static_cast<Sop1>(i.op);
        if (op >= Sop1::S_AND_SAVEEXEC_B64 && op <= Sop1::S_XNOR_SAVEEXEC_B64) {
            return true;
        }
        return is_exec(i.dst);
    }
    case Enc::VOPC:
    case Enc::VOP3:
        if (i.op < 256) {
            const u16 base = i.op < 0x80 ? (i.op & 0x70) : (i.op & 0xF0);
            // V_CMPX_* families: 0x10, 0x30, 0x50, 0x70, 0x90, 0xB0, 0xD0, 0xF0.
            return (base & 0x10) != 0 || is_exec(i.sdst);
        }
        return i.vop3 && is_exec(i.sdst);
    default:
        return false;
    }
}

// Writes VCC (implicitly or as its scalar destination): what s_mov_b64 exec,
// vcc then restores is no longer the exec saved there. The decoder gives every
// VOP2 sdst = vcc, but only the carry ops write it.
bool WritesVcc(const Inst& i) {
    auto is_vcc = [](u16 code) { return code == Operand::VccLo || code == Operand::VccHi; };
    switch (i.enc) {
    case Enc::SOP1:
    case Enc::SOP2:
    case Enc::SOPK:
    case Enc::SMRD: {
        bool hit = false;
        ForEachSgprWrite(i, [&](u32 reg, u32 count) {
            hit = hit || (reg <= Operand::VccHi && reg + count > Operand::VccLo);
        });
        return hit;
    }
    case Enc::VOPC:
        return true;
    case Enc::VOP2:
        switch (static_cast<Vop>(i.op)) {
        case Vop::V_ADD_I32:
        case Vop::V_SUB_I32:
        case Vop::V_SUBREV_I32:
        case Vop::V_ADDC_U32:
        case Vop::V_SUBB_U32:
        case Vop::V_SUBBREV_U32:
            return true;
        default:
            return false;
        }
    case Enc::VOP1:
    case Enc::VOP3:
        if (static_cast<Vop>(i.op) == Vop::V_READFIRSTLANE_B32 || static_cast<Vop>(i.op) == Vop::V_READLANE_B32) {
            return is_vcc(i.dst);
        }
        return i.enc == Enc::VOP3 && i.sdst != 0xFFFF && is_vcc(i.sdst);
    default:
        return false;
    }
}

// Per instruction: whether this lane is surely on (exec_lo != 0u) before it
// runs, so its lane writes need no exec guard. Lanes run one per thread, so a
// s_cbranch_execz skips the region for exactly the lanes that are off: on its
// fall-through (and s_cbranch_execnz's target) the lane is on. A forward
// must-analysis over the basic blocks, edge-sensitive for those branches,
// that also tracks the SGPR pairs holding exec saved while the lane was on
// (s_mov_b64 / s_*_saveexec_b64), so restoring them (s_mov_b64 exec or
// s_or_b64 exec, exec, saved) turns the lane back on.
std::vector<bool> LaneOn(const std::vector<Inst>& code) {
    static const bool kLaneOnVcc = std::getenv("DC_NO_LANE_ON_VCC") == nullptr; // old: exec saved in VCC not tracked
    const size_t n = code.size();
    struct State {
        bool on = true;
        std::array<bool, Operand::SgprMax + 1> saved{}; // SGPR is nonzero for this lane
        bool vcc = false; // VCC is nonzero for this lane (exec saved there)
        bool operator==(const State&) const = default;
    };
    auto meet = [](State& a, const State& b) {
        a.on = a.on && b.on;
        a.vcc = a.vcc && b.vcc;
        for (size_t r = 0; r < a.saved.size(); ++r) {
            a.saved[r] = a.saved[r] && b.saved[r];
        }
    };
    State top;
    top.saved.fill(true);
    top.vcc = true;
    const State entry; // all lanes on, no copies

    // An operand pair surely nonzero for this lane.
    auto on_src = [](const State& s, u16 code) {
        if (code == Operand::ExecLo) {
            return s.on;
        }
        if (code == Operand::IntPosMax + 1) { // -1: all lanes
            return true;
        }
        if (code == Operand::VccLo) {
            return s.vcc;
        }
        return code < Operand::SgprMax && s.saved[code] && s.saved[code + 1u];
    };
    auto step = [&](State& s, const Inst& i) {
        const State before = s;
        ForEachSgprWrite(i, [&](u32 reg, u32 count) {
            for (u32 r = reg; r < reg + count && r <= Operand::SgprMax; ++r) {
                s.saved[r] = false;
            }
        });
        if (WritesVcc(i)) {
            s.vcc = false;
        }
        auto set_saved = [&](u16 dst, bool v) {
            if (dst < Operand::SgprMax) {
                s.saved[dst] = s.saved[dst + 1u] = v;
            } else if (dst == Operand::VccLo && kLaneOnVcc) {
                s.vcc = v;
            }
        };
        const bool to_exec = i.dst == Operand::ExecLo;
        if (i.enc == Enc::SOP1) {
            const auto op = static_cast<Sop1>(i.op);
            if (op == Sop1::S_MOV_B64) {
                if (to_exec) {
                    s.on = on_src(before, i.src[0]);
                } else {
                    set_saved(i.dst, on_src(before, i.src[0]));
                }
                return;
            }
            if (op >= Sop1::S_AND_SAVEEXEC_B64 && op <= Sop1::S_XNOR_SAVEEXEC_B64) {
                set_saved(i.dst, before.on);
                s.on = op == Sop1::S_OR_SAVEEXEC_B64 && (before.on || on_src(before, i.src[0]));
                return;
            }
        }
        if (i.enc == Enc::SOP2 && to_exec) {
            s.on = static_cast<Sop2>(i.op) == Sop2::S_OR_B64 && (on_src(before, i.src[0]) || on_src(before, i.src[1]));
            return;
        }
        if (WritesExec(i)) {
            s.on = false;
        }
    };

    // Basic blocks as Exactness::Reaching builds them.
    auto index_of = [&](u32 pc) {
        for (size_t t = 0; t < n; ++t) {
            if (code[t].pc == pc) {
                return t;
            }
        }
        return n;
    };
    auto is_end = [](const Inst& i) { return i.enc == Enc::SOPP && static_cast<Sopp>(i.op) == Sopp::S_ENDPGM; };
    std::vector<bool> leader(n + 1, false);
    leader[0] = true;
    for (size_t k = 0; k < n; ++k) {
        if (IsBranch(code[k])) {
            leader[index_of(BranchTarget(code[k]))] = true;
        }
        if (IsBranch(code[k]) || is_end(code[k])) {
            leader[k + 1] = true;
        }
    }
    std::vector<size_t> block_start, block_of(n, 0);
    for (size_t k = 0; k < n; ++k) {
        if (leader[k]) {
            block_start.push_back(k);
        }
        block_of[k] = block_start.size() - 1;
    }
    const size_t nb = block_start.size();
    auto block_end = [&](size_t b) { return b + 1 < nb ? block_start[b + 1] : n; };
    // Per block: predecessors and whether the lane is surely on along that edge.
    struct Edge {
        size_t from;
        int lane; // -1: as the predecessor leaves it, 0: off, 1: on
    };
    std::vector<std::vector<Edge>> preds(nb);
    for (size_t b = 0; b < nb; ++b) {
        const Inst& i = code[block_end(b) - 1];
        const bool jump = IsBranch(i) && static_cast<Sopp>(i.op) == Sopp::S_BRANCH;
        const bool execz = IsBranch(i) && static_cast<Sopp>(i.op) == Sopp::S_CBRANCH_EXECZ;
        const bool execnz = IsBranch(i) && static_cast<Sopp>(i.op) == Sopp::S_CBRANCH_EXECNZ;
        const size_t t = IsBranch(i) ? index_of(BranchTarget(i)) : n;
        const bool falls = !is_end(i) && !jump && block_end(b) < n;
        if (t < n && falls && block_of[t] == b + 1) {
            preds[b + 1].push_back({b, -1}); // both ways to the same block
            continue;
        }
        if (t < n) {
            preds[block_of[t]].push_back({b, execz ? 0 : execnz ? 1 : -1});
        }
        if (falls) {
            preds[b + 1].push_back({b, execz ? 1 : execnz ? 0 : -1});
        }
    }

    std::vector<State> in(nb, top), out(nb, top);
    for (bool changed = true; changed;) {
        changed = false;
        for (size_t b = 0; b < nb; ++b) {
            State s = b == 0 ? entry : top;
            for (const Edge& e : preds[b]) {
                State o = out[e.from];
                if (e.lane >= 0) {
                    o.on = e.lane == 1;
                }
                meet(s, o);
            }
            in[b] = s;
            for (size_t k = block_start[b]; k < block_end(b); ++k) {
                step(s, code[k]);
            }
            if (!(out[b] == s)) {
                out[b] = s;
                changed = true;
            }
        }
    }
    std::vector<bool> on(n, false);
    for (size_t b = 0; b < nb; ++b) {
        State s = in[b];
        for (size_t k = block_start[b]; k < block_end(b); ++k) {
            on[k] = s.on;
            step(s, code[k]);
        }
    }
    return on;
}

bool IsImageSample(u16 op) {
    return op >= static_cast<u16>(Mimg::IMAGE_SAMPLE) && op <= static_cast<u16>(Mimg::IMAGE_GET_LOD);
}

bool IsImageCompare(u16 op) {
    switch (static_cast<Mimg>(op)) {
    case Mimg::IMAGE_SAMPLE_C: case Mimg::IMAGE_SAMPLE_C_CL: case Mimg::IMAGE_SAMPLE_C_D:
    case Mimg::IMAGE_SAMPLE_C_D_CL: case Mimg::IMAGE_SAMPLE_C_L: case Mimg::IMAGE_SAMPLE_C_B:
    case Mimg::IMAGE_SAMPLE_C_B_CL: case Mimg::IMAGE_SAMPLE_C_LZ: case Mimg::IMAGE_SAMPLE_C_O:
    case Mimg::IMAGE_SAMPLE_C_CL_O: case Mimg::IMAGE_SAMPLE_C_D_O: case Mimg::IMAGE_SAMPLE_C_D_CL_O:
    case Mimg::IMAGE_SAMPLE_C_L_O: case Mimg::IMAGE_SAMPLE_C_B_O: case Mimg::IMAGE_SAMPLE_C_B_CL_O:
    case Mimg::IMAGE_SAMPLE_C_LZ_O: case Mimg::IMAGE_GATHER4_C: case Mimg::IMAGE_GATHER4_C_CL:
    case Mimg::IMAGE_GATHER4_C_L: case Mimg::IMAGE_GATHER4_C_B: case Mimg::IMAGE_GATHER4_C_B_CL:
    case Mimg::IMAGE_GATHER4_C_LZ: case Mimg::IMAGE_GATHER4_C_LZ_O:
        return true;
    default:
        return false;
    }
}

// A source reading memory through a loaded base (SgprExpr::LoadPtr / LoadBuf).
bool HasLoad(const SgprSource& s) {
    if (s.kind != SgprSource::Computed || !s.expr) {
        return false;
    }
    return s.expr->op == SgprExpr::LoadPtr || s.expr->op == SgprExpr::LoadBuf || HasLoad(s.expr->a) ||
           HasLoad(s.expr->b);
}

// Work group dims (bits 0-2) a source depends on.
u8 GroupIdDims(const SgprSource& s) {
    if (s.kind == SgprSource::GroupId) {
        return static_cast<u8>(1u << (s.offset & 3u));
    }
    if (s.kind == SgprSource::Computed && s.expr) {
        return GroupIdDims(s.expr->a) | GroupIdDims(s.expr->b);
    }
    return 0;
}

// Replaces S_SWAPPC_B64 (call into the fetch subroutine) with the subroutine's
// code. The callee address comes from user data, so it is known per draw.
bool InlineFetch(Program& p, const BuildInput& in) {
    for (size_t idx = 0; idx < p.code.size(); ++idx) {
        const Inst& call = p.code[idx];
        if (call.enc != Enc::SOP1 || static_cast<Sop1>(call.op) != Sop1::S_SWAPPC_B64) {
            continue;
        }
        Provenance prov(in.num_user_sgprs);
        for (size_t k = 0; k < idx; ++k) {
            prov.Step(p.code[k]);
        }
        const SgprSource lo = prov.Get(call.src[0]);
        const SgprSource hi = prov.Get(call.src[0] + 1u);
        if (lo.kind != SgprSource::UserData || hi.kind != SgprSource::UserData) {
            DC_WARN("shader %#llx: fetch subroutine address is not in user data", p.address);
            return false;
        }
        const u64 target = u64(in.user_data[lo.ud]) | (u64(in.user_data[hi.ud]) << 32);
        if (!in.fetch_code && !Readable(target, 16)) {
            DC_WARN("shader %#llx: fetch subroutine %#llx is not mapped", p.address, target);
            return false;
        }
        const u32* fcode = in.fetch_code ? in.fetch_code : reinterpret_cast<const u32*>(target);
        auto fetch = DecodeProgram(fcode, 4096, true);
        p.fetch_bytes = fetch.empty() ? 0 : fetch.back().pc + fetch.back().size * 4;
        if (!fetch.empty() && fetch.back().enc == Enc::SOP1 &&
            static_cast<Sop1>(fetch.back().op) == Sop1::S_SETPC_B64) {
            fetch.pop_back();
        }
        p.hash = HashCode(fetch, fcode, p.hash);
        for (Inst& f : fetch) {
            f.pc += kFetchPcBase;
        }
        p.fetch_address = target;
        p.fetch_ud = lo.ud;
        p.code.erase(p.code.begin() + static_cast<long>(idx));
        p.code.insert(p.code.begin() + static_cast<long>(idx), fetch.begin(), fetch.end());
        return true;
    }
    return true;
}

} // namespace

u32 Program::LinearBaseOf(u32 pc) const {
    for (const auto& [lpc, slot] : linear_base_by_pc) {
        if (lpc == pc) {
            return slot;
        }
    }
    return ~0u;
}

u32 Program::ImageSlot(u32 pc) const {
    for (const auto& [ipc, slot] : image_slot_by_pc) {
        if (ipc == pc) {
            return slot;
        }
    }
    return 0;
}

std::unique_ptr<Program> BuildProgram(const BuildInput& in) {
    if (!in.code && !Readable(in.address, 64)) {
        return nullptr;
    }
    auto p = std::make_unique<Program>();
    p->stage = in.stage;
    p->address = in.address;
    p->num_user_sgprs = in.num_user_sgprs;
    p->vgpr_comp_cnt = in.vgpr_comp_cnt;
    p->compute_rsrc2 = in.compute_rsrc2;

    const u32* code = in.code ? in.code : reinterpret_cast<const u32*>(in.address);
    p->code = DecodeProgram(code);
    if (p->code.empty()) {
        return nullptr;
    }
    p->hash = HashCode(p->code, code, static_cast<u64>(in.stage));
    if (!InlineFetch(*p, in)) {
        return nullptr;
    }

    Exactness exact(p->code);
    Provenance prov(in.num_user_sgprs, in.stage, in.compute_rsrc2);
    bool v0_written = false; // the vertex index is still in v0
    // Provenance follows program order. A label only jumps reach (the
    // instruction before it is S_BRANCH or S_ENDPGM) starts from the state
    // of the jump to it instead of the code it follows: GT7's movie shader
    // reloads s[0:7] in its HDR branch, and its SDR branch, after an
    // S_BRANCH, still samples the luma T# from user data.
    std::unordered_map<u32, Provenance::State> jump_states; // label pc -> state of the last jump to it
    bool falls_through = true;
    for (const Inst& i : p->code) {
        if (!jump_states.empty()) {
            if (auto it = jump_states.find(i.pc); it != jump_states.end()) {
                // DC_NO_JUMP_PROVENANCE=1: program order only, as before (A/B).
                static const bool off = std::getenv("DC_NO_JUMP_PROVENANCE") != nullptr;
                if (!falls_through && !off && it->second != prov.All()) {
                    static int logged = 0;
                    if (logged < 40) {
                        ++logged;
                        DC_INFO("shader %#llx: state at label %#x taken from the jump to it",
                                (unsigned long long)p->address, i.pc);
                    }
                    prov.SetAll(it->second);
                }
                jump_states.erase(it);
            }
        }
        if (in.stage == Stage::Vertex && !v0_written && i.pc >= kFetchPcBase &&
            (i.enc == Enc::MUBUF || i.enc == Enc::MTBUF) && i.idxen && !i.offen && i.vaddr == 0 &&
            i.soffset == 128 && !i.addr64 && !i.lds && !i.tfe &&
            (i.enc == Enc::MTBUF ? i.op <= static_cast<u16>(Mtbuf::TBUFFER_LOAD_FORMAT_XYZW)
                                 : i.op <= static_cast<u16>(Mubuf::BUFFER_LOAD_FORMAT_XYZW))) {
            VertexInput v;
            v.pc = i.pc;
            for (u32 k = 0; k < 4; ++k) {
                v.vsharp[k] = prov.Get(i.srsrc + k);
            }
            v.offset = i.offset;
            v.count = static_cast<u8>(i.op + 1);
            v.typed = i.enc == Enc::MTBUF;
            v.dfmt = i.dfmt;
            v.nfmt = i.nfmt;
            // V#s read through loaded bases stay with the shader's own fetch.
            if (std::all_of(v.vsharp.begin(), v.vsharp.end(), [](const SgprSource& s) {
                    return s.kind != SgprSource::Unknown && !HasLoad(s);
                })) {
                p->vertex_inputs.push_back(v);
            }
        }
        // Anything that may write v0 ends the inputs we can hand to the host.
        if (((i.enc == Enc::VOP1 || i.enc == Enc::VOP2 || i.enc == Enc::VOP3) && i.dst == 0) ||
            ((i.enc == Enc::MUBUF || i.enc == Enc::MTBUF || i.enc == Enc::MIMG || i.enc == Enc::DS) &&
             i.vdata == 0) ||
            i.enc == Enc::VINTRP) {
            v0_written = true;
        }
        if (IsBranch(i)) {
            p->has_branches = true;
            p->labels.push_back(BranchTarget(i));
        }
        p->writes_exec |= WritesExec(i);
        p->cross_lane |= CrossLane(i);
        p->uses_lds |= i.enc == Enc::DS;
        p->uses_barrier |= i.enc == Enc::SOPP && static_cast<Sopp>(i.op) == Sopp::S_BARRIER;
        p->uses_atomic |= i.enc == Enc::MUBUF && static_cast<Mubuf>(i.op) >= Mubuf::BUFFER_ATOMIC_SWAP &&
                          static_cast<Mubuf>(i.op) <= Mubuf::BUFFER_ATOMIC_FMAX;
        {
            const u16 op = i.op;
            p->writes_memory |= (i.enc == Enc::MUBUF && ((op >= 4 && op <= 7) || (op >= 24 && op <= 31) || op >= 48)) ||
                                (i.enc == Enc::MTBUF && op >= 4 && op <= 7) ||
                                (i.enc == Enc::MIMG && ((op >= 8 && op <= 9) || (op >= 15 && op <= 31)));
        }

        switch (i.enc) {
        case Enc::EXP:
            if (i.target >= ExpTarget::Param0) {
                p->param_mask |= 1u << (i.target - ExpTarget::Param0);
            } else if (i.target == ExpTarget::Pos0) {
                p->exports_position = true;
            } else if (i.target < 8) {
                p->mrt_mask |= static_cast<u8>(1u << i.target);
            } else if (i.target == ExpTarget::MrtZ) {
                p->exports_depth = true;
            }
            break;
        case Enc::VINTRP:
            p->attr_mask |= 1u << i.attr;
            if (static_cast<Vintrp>(i.op) == Vintrp::V_INTERP_MOV_F32) {
                p->attr_flat_mask |= 1u << i.attr;
                if (i.src[0] - Operand::Vgpr0 != 2) { // P10 / P20, not P0
                    p->attr_vertex_mask |= 1u << i.attr;
                }
            }
            break;
        case Enc::DS:
            if (static_cast<Ds>(i.op) == Ds::DS_SWIZZLE_B32) {
                p->uses_quad_ops = true;
            }
            break;
        case Enc::MIMG: {
            ImageResource r;
            for (u32 k = 0; k < 8; ++k) {
                r.tsharp[k] = prov.Get(i.srsrc + k);
            }
            r.has_sampler = IsImageSample(i.op);
            if (r.has_sampler) {
                for (u32 k = 0; k < 4; ++k) {
                    r.ssharp[k] = prov.Get(i.ssamp + k);
                }
                u32 s_idx = 0;
                for (; s_idx < p->samplers.size(); ++s_idx) {
                    if (p->samplers[s_idx] == r.ssharp) {
                        break;
                    }
                }
                if (s_idx == p->samplers.size()) {
                    p->samplers.push_back(r.ssharp);
                }
                r.sampler_index = s_idx;
            }
            r.storage = i.op >= static_cast<u16>(Mimg::IMAGE_STORE) &&
                        i.op < static_cast<u16>(Mimg::IMAGE_SAMPLE) &&
                        static_cast<Mimg>(i.op) != Mimg::IMAGE_GET_RESINFO;
            r.reads = i.op < static_cast<u16>(Mimg::IMAGE_STORE) ||
                      (i.op > static_cast<u16>(Mimg::IMAGE_GET_RESINFO) && i.op < static_cast<u16>(Mimg::IMAGE_SAMPLE));
            r.compare = IsImageCompare(i.op);
            u32 slot = 0;
            for (; slot < p->images.size(); ++slot) {
                const ImageResource& e = p->images[slot];
                if (e.tsharp == r.tsharp && e.ssharp == r.ssharp) {
                    break;
                }
            }
            if (slot == p->images.size()) {
                p->images.push_back(r);
            } else {
                p->images[slot].storage |= r.storage;
                p->images[slot].reads |= r.reads;
                p->images[slot].compare |= r.compare;
                p->images[slot].has_sampler |= r.has_sampler;
                if (r.has_sampler) {
                    p->images[slot].sampler_index = r.sampler_index;
                }
            }
            p->image_slot_by_pc.emplace_back(i.pc, slot);
            for (const SgprSource& t : r.tsharp) {
                p->group_id_dims |= GroupIdDims(t);
            }
            break;
        }
        default:
            break;
        }
        exact.At(static_cast<size_t>(&i - p->code.data()));
        CollectLinearBase(*p, prov, exact, i);
        exact.Step(i, SourcesExact(i, exact));
        prov.Step(i);
        if (IsBranch(i) && i.pc < kFetchPcBase && BranchTarget(i) > i.pc) {
            jump_states[BranchTarget(i)] = prov.All();
        }
        falls_through = !(i.enc == Enc::SOPP && (static_cast<Sopp>(i.op) == Sopp::S_BRANCH ||
                                                 static_cast<Sopp>(i.op) == Sopp::S_ENDPGM));
    }
    std::sort(p->labels.begin(), p->labels.end());
    p->labels.erase(std::unique(p->labels.begin(), p->labels.end()), p->labels.end());
    // DC_NO_LANE_ON: guard every lane write in programs that write exec (A/B).
    static const bool no_lane_on = std::getenv("DC_NO_LANE_ON") != nullptr;
    if (p->writes_exec && !no_lane_on) {
        p->lane_on = LaneOn(p->code);
    }
    return p;
}

bool ReadableCached(u64 addr, u64 size, SgprReadCache* cache) {
    if (!cache) {
        return Readable(addr, size);
    }
    const u64 seq = Core::Memory::VmaSeq();
    if (cache->seq != seq) {
        *cache = SgprReadCache{};
        cache->seq = seq;
    }
    for (const auto& r : cache->ranges) {
        if (addr >= r.start && addr + size <= r.end) {
            return addr != 0;
        }
    }
    u64 start = 0, bytes = 0;
    Core::Memory::VmaType type{};
    if (!addr || !Core::Memory::QueryRange(addr, &start, &bytes, &type) || addr + size > start + bytes) {
        return false;
    }
    cache->ranges[cache->next++ & 3] = {start, start + bytes};
    return true;
}


void ResolveSgprRun(const SgprSource* src, u32 n, const u32* ud, SgprReadCache* cache, u32* out) {
    const SgprSource& s0 = src[0];
    bool run = n > 1 && (s0.kind == SgprSource::PointerLoad || s0.kind == SgprSource::BufferLoad);
    for (u32 k = 1; run && k < n; ++k) {
        run = src[k].kind == s0.kind && src[k].ud == s0.ud && src[k].offset == s0.offset + 4 * k;
    }
    if (run) {
        const u64 base = s0.kind == SgprSource::PointerLoad
                             ? (u64(ud[s0.ud]) | (u64(ud[s0.ud + 1]) << 32)) & 0xFFFFFFFFFFFFull
                             : u64(ud[s0.ud]) | (u64(ud[s0.ud + 1] & 0xFFF) << 32);
        const u64 addr = base + s0.offset;
        if (ReadableCached(addr, 4ull * n, cache)) {
            std::memcpy(out, reinterpret_cast<const void*>(addr), 4ull * n);
            return;
        }
    }
    for (u32 k = 0; k < n; ++k) { // dword by dword, each unreadable one 0
        out[k] = ResolveSgpr(src[k], ud, cache);
    }
}

u32 ResolveSgpr(const SgprSource& src, const u32* ud, SgprReadCache* cache) {
    switch (src.kind) {
    case SgprSource::UserData:
        return ud[src.ud];
    case SgprSource::Constant:
        return src.offset;
    case SgprSource::Computed: {
        const u32 a = ResolveSgpr(src.expr->a, ud, cache);
        const u32 b = ResolveSgpr(src.expr->b, ud, cache);
        switch (src.expr->op) {
        case SgprExpr::And: return a & b;
        case SgprExpr::Or: return a | b;
        case SgprExpr::Add: return a + b;
        case SgprExpr::Mul: return a * b;
        case SgprExpr::Lshl: return a << (b & 31u);
        case SgprExpr::Lshr: return a >> (b & 31u);
        case SgprExpr::Bfe: { // b: offset in [4:0], width in [22:16]
            const u32 offset = b & 31u, width = (b >> 16) & 127u;
            const u32 v = a >> offset;
            return width == 0 ? 0 : width >= 32 ? v : v & ((1u << width) - 1u);
        }
        case SgprExpr::LoadPtr:
        case SgprExpr::LoadBuf: {
            const u64 hi = src.expr->op == SgprExpr::LoadBuf ? (b & 0xFFFu) : (b & 0xFFFFu);
            const u64 addr = (u64(a) | (hi << 32)) & ~3ull;
            if (!addr || !ReadableCached(addr, 4, cache)) {
                return 0;
            }
            u32 v;
            std::memcpy(&v, reinterpret_cast<const void*>(addr), 4);
            return v;
        }
        }
        return 0;
    }
    case SgprSource::GroupId:
        return 0;
    case SgprSource::PointerLoad: {
        const u64 base = (u64(ud[src.ud]) | (u64(ud[src.ud + 1]) << 32)) & 0xFFFFFFFFFFFFull;
        const u64 addr = base + src.offset;
        if (!ReadableCached(addr, 4, cache)) {
            return 0;
        }
        u32 v;
        std::memcpy(&v, reinterpret_cast<const void*>(addr), 4);
        return v;
    }
    case SgprSource::BufferLoad: {
        const u64 base = u64(ud[src.ud]) | (u64(ud[src.ud + 1] & 0xFFF) << 32);
        const u64 addr = base + src.offset;
        if (!ReadableCached(addr, 4, cache)) {
            return 0;
        }
        u32 v;
        std::memcpy(&v, reinterpret_cast<const void*>(addr), 4);
        return v;
    }
    default:
        return 0;
    }
}

bool LinearBaseVa(const LinearBase& b, const u32* ud, SgprReadCache* cache, u64* va) {
    const u32 w0 = ResolveSgpr(b.words[0], ud, cache);
    const u32 w1 = ResolveSgpr(b.words[1], ud, cache);
    *va = b.kind == LinearBase::Pointer ? (u64(w0) | (u64(w1) << 32)) & 0xFFFFFFFFFFFFull
                                        : u64(w0) | (u64(w1 & 0xFFF) << 32);
    return *va != 0 && (*va & 3) == 0;
}

bool LinearBaseRange(const LinearBase& b, const u32* ud, SgprReadCache* cache, u64* va, u64* bytes,
                     bool* stride4) {
    if (b.window_only) {
        return false;
    }
    const u32 w0 = ResolveSgpr(b.words[0], ud, cache);
    const u32 w1 = ResolveSgpr(b.words[1], ud, cache);
    if (stride4) {
        *stride4 = b.kind != LinearBase::VBuffer || ((w1 >> 16) & 3) == 0;
    }
    switch (b.kind) {
    case LinearBase::Pointer:
        *va = (u64(w0) | (u64(w1) << 32)) & 0xFFFFFFFFFFFFull;
        *bytes = b.extent;
        break;
    case LinearBase::VBase:
        *va = u64(w0) | (u64(w1 & 0xFFF) << 32);
        *bytes = b.extent;
        break;
    case LinearBase::VBuffer: {
        const u32 stride = (w1 >> 16) & 0x3FFF;
        if (b.unbounded || (b.stride0 && stride != 0)) {
            return false;
        }
        const u32 records = ResolveSgpr(b.words[2], ud, cache);
        *va = u64(w0) | (u64(w1 & 0xFFF) << 32);
        *bytes = (stride && !b.scalar ? u64(records) * stride : u64(records)) + b.extent;
        break;
    }
    }
    return *va != 0 && (*va & 3) == 0;
}

} // namespace Gpu::Shader
