#include "suite.h"

typedef struct VmState {
    uint64_t regs[8];
    uint64_t stack[16];
    uint32_t sp;
    uint32_t pc;
    uint32_t call_stack[8];
    uint32_t csp;
    uint32_t running;
} VmState;

typedef struct VmInsn {
    uint8_t op;
    uint8_t dst;
    uint8_t src;
    uint8_t pad;
    uint32_t imm;
} VmInsn;

typedef int (*vm_op_fn)(VmState *, const VmInsn *);

enum {
    OP_MOVI = 0,
    OP_ADD,
    OP_SUB,
    OP_MUL_MIX,
    OP_XOR_ROT,
    OP_SHL_ADD,
    OP_CMP_LT_BR,
    OP_PUSH,
    OP_POP,
    OP_CALL,
    OP_RET,
    OP_HALT,
    OP_COUNT
};

__attribute__((noinline)) static int op_movi(VmState *s, const VmInsn *in) {
    s->regs[in->dst & 7] = (uint64_t)in->imm;
    return 1;
}
__attribute__((noinline)) static int op_add(VmState *s, const VmInsn *in) {
    s->regs[in->dst & 7] += s->regs[in->src & 7] + (uint64_t)in->imm;
    return 1;
}
__attribute__((noinline)) static int op_sub(VmState *s, const VmInsn *in) {
    s->regs[in->dst & 7] -= s->regs[in->src & 7] + (uint64_t)in->imm;
    return 1;
}
__attribute__((noinline)) static int op_mul_mix(VmState *s, const VmInsn *in) {
    uint64_t a = s->regs[in->dst & 7];
    uint64_t b = s->regs[in->src & 7] | 1ULL;
    s->regs[in->dst & 7] = (a * 0x100000001B3ULL) ^ (b + in->imm);
    return 1;
}
__attribute__((noinline)) static int op_xor_rot(VmState *s, const VmInsn *in) {
    uint64_t a = s->regs[in->dst & 7] ^ s->regs[in->src & 7];
    uint32_t sh = in->imm & 63u;
    s->regs[in->dst & 7] = sh ? ((a << sh) | (a >> (64u - sh))) : a;
    return 1;
}
__attribute__((noinline)) static int op_shl_add(VmState *s, const VmInsn *in) {
    uint64_t a = s->regs[in->dst & 7];
    uint64_t b = s->regs[in->src & 7];
    s->regs[in->dst & 7] = ((a >> 3) + (b << 5)) ^ ((uint64_t)in->imm * 2654435761ULL);
    return 1;
}
__attribute__((noinline)) static int op_cmp_lt_br(VmState *s, const VmInsn *in) {
    if (s->regs[in->dst & 7] < s->regs[in->src & 7]) {
        s->pc = in->imm;
        return 0;
    }
    return 1;
}
__attribute__((noinline)) static int op_push(VmState *s, const VmInsn *in) {
    if (s->sp < 16u) {
        s->stack[s->sp++] = s->regs[in->dst & 7];
    }
    return 1;
}
__attribute__((noinline)) static int op_pop(VmState *s, const VmInsn *in) {
    if (s->sp > 0u) {
        s->regs[in->dst & 7] ^= s->stack[--s->sp];
    }
    return 1;
}
__attribute__((noinline)) static int op_call(VmState *s, const VmInsn *in) {
    if (s->csp < 8u) {
        s->call_stack[s->csp++] = s->pc + 1u;
        s->pc = in->imm;
        return 0;
    }
    return 1;
}
__attribute__((noinline)) static int op_ret(VmState *s, const VmInsn *in) {
    (void)in;
    if (s->csp > 0u) {
        s->pc = s->call_stack[--s->csp];
        return 0;
    }
    return 1;
}
__attribute__((noinline)) static int op_halt(VmState *s, const VmInsn *in) {
    (void)in;
    s->running = 0;
    return 0;
}

static volatile vm_op_fn g_vm_ops[OP_COUNT] = {
    op_movi,
    op_add,
    op_sub,
    op_mul_mix,
    op_xor_rot,
    op_shl_add,
    op_cmp_lt_br,
    op_push,
    op_pop,
    op_call,
    op_ret,
    op_halt,
};

uint32_t bench_bytecode_vm(void) {
    static const VmInsn prog[] = {
        /* 0 */ {OP_MOVI, 0, 0, 0, 0x13579BDFu},
        /* 1 */ {OP_MOVI, 1, 0, 0, 0u},
        /* 2 */ {OP_MOVI, 2, 0, 0, 20000u},
        /* 3 */ {OP_MOVI, 3, 0, 0, 1u},
        /* 4 */ {OP_CALL, 0, 0, 0, 9u},
        /* 5 */ {OP_ADD, 1, 3, 0, 0u},
        /* 6 */ {OP_SUB, 4, 3, 0, 3u},
        /* 7 */ {OP_CMP_LT_BR, 1, 2, 0, 4u},
        /* 8 */ {OP_HALT, 0, 0, 0, 0u},
        /* 9: subroutine */
        /* 9 */ {OP_PUSH, 0, 0, 0, 0u},
        /* 10 */ {OP_MUL_MIX, 0, 1, 0, 17u},
        /* 11 */ {OP_XOR_ROT, 0, 4, 0, 7u},
        /* 12 */ {OP_SHL_ADD, 4, 0, 0, 31u},
        /* 13 */ {OP_POP, 4, 0, 0, 0u},
        /* 14 */ {OP_RET, 0, 0, 0, 0u},
    };

    VmState st;
    memset(&st, 0, sizeof(st));
    st.running = 1;
    uint32_t steps = 0;
    while (st.running && steps < 400000u) {
        const VmInsn *in = &prog[st.pc];
        vm_op_fn fn = g_vm_ops[in->op];
        if (fn(&st, in)) {
            st.pc++;
        }
        steps++;
    }
    uint64_t h = st.regs[0] ^ st.regs[4] ^ ((uint64_t)steps << 16);
    return (uint32_t)(h ^ (h >> 32));
}
