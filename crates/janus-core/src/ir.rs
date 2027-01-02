//! Guest-agnostic multi-block CFG IR with explicit memory ordering and flag metadata.

use std::fmt;

#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum GuestArch {
    X86_64,
    I386,
    Arm64,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum HostArch {
    Arm64,
    X86_64,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum Width {
    B8 = 1,
    B16 = 2,
    B32 = 4,
    B64 = 8,
}

impl Width {
    pub fn is_64(self) -> bool {
        matches!(self, Width::B64)
    }

    pub fn bytes(self) -> u32 {
        self as u32
    }
}

/// Memory ordering lives in IR so Apple Silicon TSO and non-TSO ARM64 share one frontend.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum MemOrder {
    Relaxed,
    Tso,
    Acquire,
    Release,
    SeqCst,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum CondCode {
    E,
    Ne,
    L,
    Le,
    G,
    Ge,
    B,
    Be,
    A,
    Ae,
    S,
    Ns,
    O,
    No,
    P,
    Np,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum AluBinOp {
    Add,
    Sub,
    Mul,
    And,
    Or,
    Xor,
    Shl,
    Shr,
    Sar,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum Operand {
    Reg(u8),
    Imm(u64),
    Mem(MemAddr),
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum SegBase {
    None,
    Fs,
    Gs,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum IndexExt {
    None,
    Uxtw,
    Sxtw,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub struct MemAddr {
    pub seg: SegBase,
    pub abs_base: Option<u64>,
    pub base: Option<u8>,
    pub index: Option<u8>,
    pub index_ext: IndexExt,
    pub scale: u8,
    pub disp: i32,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum SimdElem {
    F32,
    F64,
    I8,
    I16,
    I32,
    I64,
    Bits128,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum FpBinOp {
    Add,
    Sub,
    Mul,
    Div,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum ShiftKind {
    Lsl,
    Lsr,
    Asr,
    Ror,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum CondSelOp {
    Plain,
    Inc,
    Inv,
    Neg,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum BitModOp {
    Set,
    Reset,
    Complement,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum SimdBitOp {
    And,
    Or,
    Xor,
    /// `dst = (!dst) & src` (x86_64 `PANDN dst, src`, ARM64 `BIC Vd, Vsrc, Vd`).
    AndNot,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum VecPermOp {
    Zip1,
    Zip2,
    Uzp1,
    Uzp2,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum VecReduceOp {
    Add,
    Umax,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum SysReg {
    TpidrEl0,
    TpidrroEl0,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum XmmSrc {
    Reg(u8),
    Mem(MemAddr),
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub enum IrInst {
    GuestPc(u64),
    Mov {
        dst: u8,
        src: Operand,
        width: Width,
    },
    MovZx {
        dst: u8,
        src: Operand,
        src_width: Width,
    },
    MovSx {
        dst: u8,
        src: Operand,
        src_width: Width,
        dst_width: Width,
    },
    Lea {
        dst: u8,
        addr: MemAddr,
        width: Width,
    },
    Alu {
        op: AluBinOp,
        dst: u8,
        src: Operand,
        width: Width,
        set_flags: bool,
    },
    /// 3-operand ALU eliminating `dst == rhs` hazards (ARM64 native / x86_64 LEA).
    Alu3 {
        op: AluBinOp,
        dst: u8,
        lhs: u8,
        rhs: Operand,
        width: Width,
        set_flags: bool,
    },
    /// 3-operand ALU with extended RHS (`dst = lhs op (ext(rhs) << shift_amt)`).
    Alu3Ext {
        op: AluBinOp,
        dst: u8,
        lhs: u8,
        rhs: u8,
        ext_width: Width,
        signed_ext: bool,
        shift_amt: u8,
        width: Width,
        set_flags: bool,
    },
    /// ARM64 widening 32×32->64 multiply-add/sub (`SMADDL`/`SMSUBL`/`UMADDL`/`UMSUBL`/`SMULL`/`UMULL`).
    MulWidenAdd {
        dst: u8,
        mul_lhs: u8,
        mul_rhs: u8,
        addend: Option<u8>,
        signed: bool,
        negate_prod: bool,
    },
    /// ARM64 scalar FP fixed-point / unsigned `SCVTF`/`UCVTF` (divides by `2^fbits`).
    CvtIntToFpFixed {
        dst_xmm: u8,
        src_gpr: u8,
        int_width: Width,
        fp_elem: SimdElem,
        signed: bool,
        fbits: u8,
    },
    /// 3-operand ALU with shifted/optionally-inverted RHS (`dst = lhs op (shift(rhs))`).
    Alu3Shifted {
        op: AluBinOp,
        dst: u8,
        lhs: u8,
        rhs: u8,
        shift: ShiftKind,
        shift_amt: u8,
        invert_rhs: bool,
        width: Width,
        set_flags: bool,
    },
    /// ARM64 `CSEL`/`CSINC`/`CINC`/`CSINV`/`CSNEG` without clobbering flags.
    CondSelect {
        dst: u8,
        t_reg: u8,
        f_reg: u8,
        cc: CondCode,
        width: Width,
        f_op: CondSelOp,
    },
    Msub {
        dst: u8,
        mul_lhs: u8,
        mul_rhs: u8,
        minuend: u8,
        width: Width,
    },
    MulHigh {
        dst: u8,
        lhs: u8,
        rhs: u8,
        signed: bool,
    },
    Div3 {
        dst: u8,
        lhs: u8,
        rhs: u8,
        width: Width,
        signed: bool,
    },
    XmmCmpEqZero {
        dst: u8,
        src: u8,
        elem_size: Width,
    },
    /// ARM64 `CCMP`: if `cc` holds, compare `lhs` and `rhs`; else set NZCV to `nzcv`.
    CondCmp {
        lhs: u8,
        rhs: Operand,
        nzcv: u8,
        cc: CondCode,
        width: Width,
    },
    /// ARM64 `LD1 { Vt.S }[lane], [Xn]`: insert scalar loaded from memory into vector lane.
    XmmInsertLaneMem {
        dst: u8,
        addr: MemAddr,
        lane: u8,
        elem: SimdElem,
    },
    /// ARM64 `USHLL`/`USHLL2 #0`: zero-extend low/high half elements to 2× width.
    XmmZeroExt {
        dst: u8,
        src: u8,
        from_elem: Width,
        high: bool,
    },
    /// ARM64 `ADDP Dd, Vn.2D`: horizontal pair-add of two 64-bit lanes into lane 0.
    XmmPairAddU64 {
        dst: u8,
        src: u8,
    },
    /// 3-operand scalar/packed FP op (`dst = lhs op rhs`), maps to 1-ins VEX on AVX2.
    XmmFpBin3 {
        op: FpBinOp,
        dst: u8,
        lhs: u8,
        rhs: u8,
        elem: SimdElem,
        packed: bool,
    },
    /// 3-operand packed integer ADD/SUB (`dst = lhs ± rhs`), maps to 1-ins VEX on AVX2.
    XmmIntBin3 {
        dst: u8,
        lhs: u8,
        rhs: u8,
        elem: SimdElem,
        is_sub: bool,
        q: bool,
    },
    /// 3-operand bitwise SIMD (`AndNot`: `dst = (!lhs) & rhs`, matches `VPANDN` and `BIC`).
    XmmBit3 {
        op: SimdBitOp,
        dst: u8,
        lhs: u8,
        rhs: u8,
        q: bool,
    },
    /// Vector bitwise NOT (`MVN`/`NOT`).
    XmmNot {
        dst: u8,
        src: u8,
        q: bool,
    },
    /// 3-operand vector equality compare (`CMEQ Vd.T, Vn.T, Vm.T`).
    XmmCmpEq3 {
        dst: u8,
        lhs: u8,
        rhs: u8,
        elem_size: Width,
        q: bool,
    },
    /// Vector permute (`ZIP1`/`ZIP2`/`UZP1`/`UZP2`).
    XmmPermute {
        op: VecPermOp,
        dst: u8,
        lhs: u8,
        rhs: u8,
        elem_size: Width,
        q: bool,
    },
    /// Horizontal vector reduction (`ADDV`/`UMAXV`) into lane 0 with upper bits zeroed.
    XmmReduce {
        op: VecReduceOp,
        dst: u8,
        src: u8,
        elem_size: Width,
        q: bool,
    },
    /// 3-operand vector integer multiply (`MUL Vd.T, Vn.T, Vm.T`).
    XmmIntMul3 {
        dst: u8,
        lhs: u8,
        rhs: u8,
        elem: Width,
        q: bool,
    },
    /// ARM64 `UMULL.2D`/`UMULL2.2D`: widening unsigned 32×32 -> 64 multiply.
    XmmMulWidenU32 {
        dst: u8,
        lhs: u8,
        rhs: u8,
        high: bool,
    },
    /// ARM64 `SHRN`/`SHRN2`: logical shift right and narrow into lower/upper 64 bits.
    XmmShiftRightNarrow {
        dst: u8,
        src: u8,
        src_elem: Width,
        shift: u8,
        high: bool,
    },
    /// Vector integer-to-FP conversion (`SCVTF`/`UCVTF` `.2D`/`.2S`/`.4S`).
    XmmCvtIntVecToFp {
        dst: u8,
        src: u8,
        is_f64: bool,
        unsigned: bool,
        q: bool,
    },
    /// Packed vector FP square root (`FSQRT` `.2D`/`.2S`/`.4S`).
    XmmSqrtPacked {
        dst: u8,
        src: u8,
        elem: SimdElem,
        q: bool,
    },
    /// ARM64 `LD1R`: load single element from memory and replicate into all lanes.
    XmmLoadDup {
        dst: u8,
        addr: MemAddr,
        elem: Width,
        q: bool,
    },
    /// ARM64 `ST1.D`/`ST1.S`: store single vector lane to memory.
    XmmStoreLaneMem {
        addr: MemAddr,
        src: u8,
        lane: u8,
        elem: SimdElem,
    },
    /// ARM64 `INS Vd.T[dst_lane], Vn.T[src_lane]`.
    XmmInsLane {
        dst: u8,
        src: u8,
        dst_lane: u8,
        src_lane: u8,
        elem: Width,
    },
    /// Fused multiply-add/sub (`dst = acc + lhs * rhs`, or `acc - lhs * rhs` if `negate_prod`).
    XmmFma {
        dst: u8,
        acc: u8,
        lhs: u8,
        rhs: u8,
        elem: SimdElem,
        packed: bool,
        negate_prod: bool,
    },
    /// 128-bit vector constant load (`MOVI`/`MVNI`/`FMOV`).
    XmmConst {
        dst: u8,
        lo: u64,
        hi: u64,
    },
    /// Broadcast scalar GPR into all lanes (`DUP Vd.T, Wn/Xn`).
    XmmDupGpr {
        dst: u8,
        src: u8,
        elem: Width,
        q: bool,
    },
    /// Vector integer multiply-accumulate/subtract (`MLA`/`MLS` `.4H`/`.8H`/`.2S`/`.4S`).
    XmmIntMla {
        dst: u8,
        lhs: u8,
        rhs: u8,
        elem: Width,
        is_sub: bool,
        q: bool,
    },
    /// ARM64 `UMULL.4S`: widening unsigned 16-bit × 16-bit -> 32-bit multiply.
    XmmMulWidenU16 {
        dst: u8,
        lhs: u8,
        rhs: u8,
    },
    /// ARM64 `XTN.4H`: narrow 4× u32 to 4× u16 in low 64 bits (upper 64 bits zeroed).
    XmmNarrowU32ToU16 {
        dst: u8,
        src: u8,
    },
    /// ARM64 `UADDW.4S`: add 4× u32 with zero-extended 4× u16.
    XmmAddWidenU16 {
        dst: u8,
        lhs: u8,
        rhs: u8,
    },
    /// ARM64 `REV64.16B`: reverse byte order inside each 64-bit lane.
    XmmRev64Bytes {
        dst: u8,
        src: u8,
    },
    /// ARM64 `EXT.16B`: extract 16 bytes from `lhs:rhs` starting at byte offset `imm`.
    XmmExt {
        dst: u8,
        lhs: u8,
        rhs: u8,
        imm: u8,
    },
    /// ARM64 `TBL.16B`: 1..=4 register 16-byte vector table lookup.
    XmmTbl {
        dst: u8,
        base_reg: u8,
        nregs: u8,
        idx_reg: u8,
    },
    ReadSysReg {
        dst: u8,
        sys: SysReg,
    },
    AluMem {
        op: AluBinOp,
        dst_mem: MemAddr,
        src: Operand,
        width: Width,
        set_flags: bool,
        order: MemOrder,
    },
    Neg {
        dst: u8,
        width: Width,
        set_flags: bool,
    },
    Not {
        dst: u8,
        width: Width,
    },
    CMov {
        cc: CondCode,
        dst: u8,
        src: Operand,
        width: Width,
    },
    SetCc {
        cc: CondCode,
        dst: u8,
    },
    Div {
        src: Operand,
        width: Width,
        signed: bool,
    },
    MulWide {
        src: Operand,
        width: Width,
        signed: bool,
    },
    SignExtendA {
        width: Width,
    },
    Xchg {
        a: u8,
        b: u8,
        width: Width,
    },
    Cmp {
        lhs: u8,
        rhs: Operand,
        width: Width,
    },
    CmpMem {
        lhs_mem: MemAddr,
        rhs: Operand,
        width: Width,
        order: MemOrder,
    },
    Test {
        lhs: u8,
        rhs: Operand,
        width: Width,
    },
    TestMem {
        lhs_mem: MemAddr,
        rhs: Operand,
        width: Width,
        order: MemOrder,
    },
    Adc {
        dst: u8,
        src: Operand,
        width: Width,
        set_flags: bool,
    },
    Sbb {
        dst: u8,
        src: Operand,
        width: Width,
        set_flags: bool,
    },
    Bswap {
        dst: u8,
        width: Width,
    },
    Load {
        dst: u8,
        addr: MemAddr,
        width: Width,
        order: MemOrder,
    },
    Store {
        addr: MemAddr,
        src: Operand,
        width: Width,
        order: MemOrder,
    },
    Push {
        src: Operand,
        width: Width,
    },
    Pop {
        dst: u8,
        width: Width,
    },
    Syscall {
        next_rip: u64,
    },
    Int {
        vec: u8,
        next_rip: u64,
    },
    XmmMov {
        dst: u8,
        src: XmmSrc,
        elem: SimdElem,
    },
    XmmStore {
        addr: MemAddr,
        src: u8,
        elem: SimdElem,
    },
    XmmFpBin {
        op: FpBinOp,
        dst: u8,
        src: XmmSrc,
        elem: SimdElem,
        packed: bool,
    },
    XmmSqrt {
        dst: u8,
        src: XmmSrc,
        elem: SimdElem,
    },
    /// Scalar FP min/max with exact x86 semantics (`IF (dst >/< src) dst ELSE src`; returns `src` on NaN or ±0.0).
    XmmFpMinMax {
        dst: u8,
        src: XmmSrc,
        elem: SimdElem,
        is_max: bool,
    },
    XmmCmp {
        lhs: u8,
        rhs: XmmSrc,
        elem: SimdElem,
    },
    XmmIntBin {
        dst: u8,
        src: XmmSrc,
        elem: SimdElem,
        is_sub: bool,
    },
    XmmBit {
        op: SimdBitOp,
        dst: u8,
        src: XmmSrc,
    },
    XmmPshufd {
        dst: u8,
        src: XmmSrc,
        imm8: u8,
    },
    XmmCmpEq {
        dst: u8,
        src: XmmSrc,
        elem_size: Width,
    },
    /// Packed signed greater-than compare (`PCMPGTB/W/D`, ARM64 `CMGT Vd.{16B/8H/4S}`).
    XmmCmpGt {
        dst: u8,
        src: XmmSrc,
        elem_size: Width,
    },
    XmmUnpack {
        dst: u8,
        src: XmmSrc,
        elem_size: Width,
        high: bool,
    },
    XmmCvtIntToFpPacked {
        dst: u8,
        src: XmmSrc,
    },
    /// Convert 2× packed signed i32 to 2× packed f64 (x86_64 `CVTDQ2PD`, ARM64 `SSHLL.2D` + `SCVTF.2D`).
    XmmCvtI32ToF64 {
        dst: u8,
        src: XmmSrc,
    },
    /// Extract sign bit of each byte in XMM/V register to 16-bit mask in GPR (`PMOVMSKB`).
    XmmMovMaskB {
        dst_gpr: u8,
        src_xmm: u8,
    },
    /// Bit test: sets CF to bit `(bit & (width_bits - 1))` of `src` (x86_64 `BT`).
    BitTest {
        src: Operand,
        bit: Operand,
        width: Width,
    },
    /// Bit test and modify (`BTS` = 1 Set, `BTR` = 2 Reset, `BTC` = 3 Complement).
    BitTestMod {
        dst: Operand,
        bit: Operand,
        width: Width,
        op: BitModOp,
    },
    XmmShiftImm {
        dst: u8,
        elem_size: Width,
        shift: u8,
        left: bool,
        arithmetic: bool,
    },
    /// SSE2 packed integer shift by register/memory 64-bit unsigned count (`PSLL/PSRL/PSRA W/D/Q xmm, xmm/m128`).
    XmmShiftReg {
        dst: u8,
        count: XmmSrc,
        elem_size: Width,
        left: bool,
        arithmetic: bool,
    },
    /// Byte shift right of 128-bit XMM register (x86_64 `PSRLDQ`).
    XmmShiftBytesRight {
        dst: u8,
        bytes: u8,
    },
    /// Byte shift left of 128-bit XMM register (x86_64 `PSLLDQ`).
    XmmShiftBytesLeft {
        dst: u8,
        bytes: u8,
    },
    /// Packed 16× unsigned byte maximum (x86_64 `PMAXUB`, ARM64 `UMAX.16B`).
    XmmUmaxB {
        dst: u8,
        src: XmmSrc,
    },
    /// Widening multiply of two even u32 lanes into two u64 lanes (x86_64 `PMULUDQ`).
    XmmMulUdq {
        dst: u8,
        src: XmmSrc,
    },
    /// Packed FP square root supporting memory src (x86_64 `SQRTPD`/`SQRTPS`).
    XmmSqrtP {
        dst: u8,
        src: XmmSrc,
        elem: SimdElem,
    },
    XmmPackUsWb {
        dst: u8,
        src: XmmSrc,
    },
    XmmMulW {
        dst: u8,
        src: XmmSrc,
        high_unsigned: bool,
    },
    /// Signed 16-bit multiply-add adjacent pairs into 32-bit lanes (`PMADDWD`).
    XmmPmaddwd {
        dst: u8,
        src: XmmSrc,
    },
    /// Signed saturating pack of i32 lanes into i16 lanes (`PACKSSDW`).
    XmmPackSsDw {
        dst: u8,
        src: XmmSrc,
    },
    /// Signed high 16-bit multiply (`PMULHW`).
    XmmPmulhw {
        dst: u8,
        src: XmmSrc,
    },
    /// Insert 16-bit lane from GPR or memory into XMM (`PINSRW`).
    XmmPinsrw {
        dst: u8,
        src: Operand,
        imm8: u8,
    },
    /// Extract 16-bit lane from XMM to GPR, zero-extended (`PEXTRW`).
    XmmPextrw {
        dst_gpr: u8,
        src_xmm: u8,
        imm8: u8,
    },
    /// Shuffle single-precision FP lanes from `dst` (low 2) and `src` (high 2) (`SHUFPS`).
    XmmShufps {
        dst: u8,
        src: XmmSrc,
        imm8: u8,
    },
    /// Truncating packed f32 -> signed i32 conversion (`CVTTPS2DQ`).
    XmmCvttps2dq {
        dst: u8,
        src: XmmSrc,
    },
    /// Packed FP min/max with exact x86 NaN/±0.0 semantics (`MAXPS`/`MINPS`/`MAXPD`/`MINPD`).
    XmmFpMinMaxP {
        dst: u8,
        src: XmmSrc,
        elem: SimdElem,
        is_max: bool,
    },
    /// Scalar FP compare writing all-1s/0s mask into low lane, preserving upper lanes (`CMPSD`/`CMPSS`).
    XmmCmpScalar {
        dst: u8,
        src: XmmSrc,
        elem: SimdElem,
        pred: u8,
    },
    /// Memory-destination `SETcc m8`.
    SetCcMem {
        cc: CondCode,
        dst_mem: MemAddr,
    },
    /// Memory-destination `ROL`/`ROR` supporting B8/B16/B32/B64.
    RotateMem {
        dst_mem: MemAddr,
        count: Operand,
        width: Width,
        left: bool,
    },
    XmmPshufw {
        dst: u8,
        src: XmmSrc,
        imm8: u8,
        high: bool,
    },
    CvtIntToFp {
        dst_xmm: u8,
        src_gpr: u8,
        int_width: Width,
        fp_elem: SimdElem,
    },
    CvtFpToInt {
        dst_gpr: u8,
        src_xmm: u8,
        int_width: Width,
        fp_elem: SimdElem,
    },
    CvtFpMemToInt {
        dst_gpr: u8,
        src_mem: MemAddr,
        int_width: Width,
        fp_elem: SimdElem,
    },
    /// Convert signed integer in memory to scalar FP register (`CVTSI2SD`/`CVTSI2SS xmm, m32/m64`).
    CvtIntMemToFp {
        dst_xmm: u8,
        src_mem: MemAddr,
        int_width: Width,
        fp_elem: SimdElem,
    },
    CvtFpToFp {
        dst_xmm: u8,
        src_xmm: u8,
        from: SimdElem,
        to: SimdElem,
    },
    GprToXmm {
        dst_xmm: u8,
        src_gpr: u8,
        width: Width,
    },
    XmmToGpr {
        dst_gpr: u8,
        src_xmm: u8,
        width: Width,
    },
    BitScan {
        dst: u8,
        src: Operand,
        width: Width,
        reverse: bool,
        count_zeros: bool,
    },
    Rotate {
        dst: u8,
        count: Operand,
        width: Width,
        left: bool,
    },
    /// 3-operand immediate rotate (`dst = rot(src, count)`), maps to 1-ins ARM64 `EXTR`.
    Rotate3 {
        dst: u8,
        src: u8,
        count: u8,
        width: Width,
        left: bool,
    },
    RepMovs {
        elem_size: Width,
    },
    RepStos {
        elem_size: Width,
    },
    AtomicCmpXchg {
        addr: MemAddr,
        src_reg: u8,
        width: Width,
    },
    AtomicXadd {
        addr: MemAddr,
        src_reg: u8,
        width: Width,
    },
    LoadPostIdx {
        dst: u8,
        base: u8,
        delta: i16,
        width: Width,
    },
    StorePostIdx {
        base: u8,
        src: Operand,
        delta: i16,
        width: Width,
    },
    /// Store high byte (bits 8..15) of x86 legacy GPR (`AH`/`CH`/`DH`/`BH`) to memory.
    StoreHighByte {
        addr: MemAddr,
        src_base: u8,
        order: MemOrder,
    },
    Madd {
        dst: u8,
        mul_lhs: u8,
        mul_rhs: u8,
        addend: u8,
        width: Width,
    },
    /// Fused counted loop summing `cnt` contiguous `u64` elements at `[ptr]` into `acc`,
    /// preserving architectural `ptr += cnt * 8`, `cnt = 0`, and `tmp = last_loaded` (if `cnt > 0`).
    VecSumU64Loop {
        acc: u8,
        ptr: u8,
        cnt: u8,
        tmp: u8,
    },
    /// Fused strided store loop (`while idx <(=) bound { *(base + idx) = val; idx += stride; }`)
    /// lowered as an 8x-unrolled ARM64 loop + exact 1x scalar tail (preserving `idx` and flags).
    StridedStoreLoop {
        base: u8,
        idx: u8,
        stride: u8,
        val: Operand,
        bound: Operand,
        width: Width,
        inclusive: bool,
    },
    /// General unary 16-byte permutation: `out[i] = in[tbl[i]]` for `i in 0..16` (`tbl[i] < 16`).
    XmmPermBytes {
        dst: u8,
        src: u8,
        tbl: [u8; 16],
    },
    /// Pack low `f64` lanes of `lo` and `hi`: `dst = [lo.f64[0], hi.f64[0]]`.
    XmmPackF64 {
        dst: u8,
        lo: u8,
        hi: u8,
    },
    /// Extract high `f64` lane of `src` into low lane of `dst` and zero `dst[127:64]`.
    XmmExtractF64Hi {
        dst: u8,
        src: u8,
    },
    /// Horizontal pairwise `f64` add: `dst.f64[0] = src.f64[0] + src.f64[1]`, `dst[127:64] = 0`.
    XmmPairAddF64 {
        dst: u8,
        src: u8,
    },
    /// Multiply packed `f64[2]` by a broadcast lane: `dst.2d = lhs.2d * [rhs.f64[lane]; 2]`.
    XmmFpMulLaneF64 {
        dst: u8,
        lhs: u8,
        rhs: u8,
        lane: u8,
    },
    /// Fused counted `NE` loop writing contiguous 16B `src_xmm` chunks (`step_bytes = K * 16`, `K >= 2`)
    /// to `[base + idx + start_disp .. base + idx + start_disp + step_bytes)`, advancing
    /// `idx += step_bytes`, comparing `idx` vs `bound` (`B64`), preserving `idx` and flags.
    XmmFillLoop {
        base: u8,
        idx: u8,
        src_xmm: u8,
        start_disp: i32,
        step_bytes: u32,
        scale: u8,
        bound: Operand,
    },
    Fence,
    Nop,
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub enum Terminator {
    Branch {
        target: usize,
    },
    CondBranch {
        cc: CondCode,
        target: usize,
        fallthrough: usize,
    },
    CbzBranch {
        reg: u8,
        is_nz: bool,
        is64: bool,
        target: usize,
        fallthrough: usize,
    },
    DirectBranchExt {
        target_va: u64,
    },
    /// External direct CALL with in-region continuation so the ARM64 backend can emit
    /// a patchable `BL callee_body` paired with a hardware `RET` shadow RAS check.
    DirectCallExt {
        target_va: u64,
        ret_va: u64,
        fallthrough: usize,
    },
    /// Indirect register CALL with in-region continuation for 2-slot `BL` PIC + hardware `RET` shadow RAS.
    IndirectCallExt {
        reg: u8,
        ret_va: u64,
        fallthrough: usize,
    },
    /// Indirect memory CALL (`call [mem]`) with in-region continuation for 2-slot `BL` PIC + shadow RAS.
    IndirectMemCallExt {
        addr: MemAddr,
        ret_va: u64,
        fallthrough: usize,
    },
    IndirectBranch {
        reg: u8,
    },
    /// Validated static PC-relative jump table dispatch (`0 <= idx < targets.len()`).
    SwitchTable {
        idx_reg: u8,
        idx_is_32: bool,
        base_reg: u8,
        tmp_reg: u8,
        targets: Vec<usize>,
    },
    IndirectMemBranch {
        addr: MemAddr,
    },
    Return,
    /// ARM64 `RET [Rn]`: returns to the guest VA held in `reg` (default `X30`) without popping guest stack.
    Arm64Return {
        reg: u8,
    },
    Exit {
        next_rip: u64,
        reason: u32,
    },
}

#[derive(Debug, Clone)]
pub struct BasicBlock {
    pub id: usize,
    pub start_va: u64,
    pub insts: Vec<IrInst>,
    pub term: Terminator,
}

/// Side-table entry mapping native code offset -> guest PC for precise fault/SMC recovery.
#[repr(C)]
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct SideTableEntry {
    pub host_offset: u32,
    pub guest_pc: u64,
}

#[derive(Debug, Clone)]
pub struct IrRegion {
    pub arch: GuestArch,
    pub entry_va: u64,
    pub blocks: Vec<BasicBlock>,
}

impl IrRegion {
    pub fn total_insts(&self) -> usize {
        self.blocks.iter().map(|b| b.insts.len()).sum()
    }
}

impl fmt::Display for IrRegion {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        writeln!(
            f,
            "IrRegion {:?} entry=0x{:x} ({} blocks)",
            self.arch,
            self.entry_va,
            self.blocks.len()
        )?;
        for b in &self.blocks {
            writeln!(f, "  bb{} @ 0x{:x}:", b.id, b.start_va)?;
            for inst in &b.insts {
                writeln!(f, "    {:?}", inst)?;
            }
            writeln!(f, "    -> {:?}", b.term)?;
        }
        Ok(())
    }
}
