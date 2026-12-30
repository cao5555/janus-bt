#include "suite.h"

#define BT_T 8
#define BT_MAX_KEYS (2 * BT_T - 1)
#define BT_MAX_CHILDREN (2 * BT_T)

typedef struct BTreeNode {
    int n;
    int leaf;
    char *keys[BT_MAX_KEYS];
    uint64_t vals[BT_MAX_KEYS];
    struct BTreeNode *ch[BT_MAX_CHILDREN];
} BTreeNode;

static BTreeNode *bt_new_node(int leaf) {
    BTreeNode *node = (BTreeNode *)calloc(1, sizeof(BTreeNode));
    if (node) {
        node->leaf = leaf;
    }
    return node;
}

static void bt_split_child(BTreeNode *parent, int i, BTreeNode *full) {
    BTreeNode *right = bt_new_node(full->leaf);
    right->n = BT_T - 1;
    for (int j = 0; j < BT_T - 1; j++) {
        right->keys[j] = full->keys[j + BT_T];
        right->vals[j] = full->vals[j + BT_T];
    }
    if (!full->leaf) {
        for (int j = 0; j < BT_T; j++) {
            right->ch[j] = full->ch[j + BT_T];
        }
    }
    full->n = BT_T - 1;

    if (parent->n - i > 0) {
        memmove(&parent->ch[i + 2], &parent->ch[i + 1], (size_t)(parent->n - i) * sizeof(BTreeNode *));
    }
    parent->ch[i + 1] = right;

    if (parent->n - i > 0) {
        memmove(&parent->keys[i + 1], &parent->keys[i], (size_t)(parent->n - i) * sizeof(char *));
        memmove(&parent->vals[i + 1], &parent->vals[i], (size_t)(parent->n - i) * sizeof(uint64_t));
    }
    parent->keys[i] = full->keys[BT_T - 1];
    parent->vals[i] = full->vals[BT_T - 1];
    parent->n++;
}

static void bt_insert_nonfull(BTreeNode *node, char *k, uint64_t v) {
    int i = node->n - 1;
    if (node->leaf) {
        while (i >= 0 && strcmp(k, node->keys[i]) < 0) {
            node->keys[i + 1] = node->keys[i];
            node->vals[i + 1] = node->vals[i];
            i--;
        }
        node->keys[i + 1] = k;
        node->vals[i + 1] = v;
        node->n++;
    } else {
        while (i >= 0 && strcmp(k, node->keys[i]) < 0) {
            i--;
        }
        i++;
        if (node->ch[i]->n == BT_MAX_KEYS) {
            bt_split_child(node, i, node->ch[i]);
            if (strcmp(k, node->keys[i]) > 0) {
                i++;
            }
        }
        bt_insert_nonfull(node->ch[i], k, v);
    }
}

static void bt_insert(BTreeNode **root, const char *key, uint64_t val) {
    char *kcopy = strdup(key);
    if (!kcopy) {
        return;
    }
    BTreeNode *r = *root;
    if (r->n == BT_MAX_KEYS) {
        BTreeNode *s = bt_new_node(0);
        *root = s;
        s->ch[0] = r;
        bt_split_child(s, 0, r);
        bt_insert_nonfull(s, kcopy, val);
    } else {
        bt_insert_nonfull(r, kcopy, val);
    }
}

static int bt_lookup(const BTreeNode *node, const char *key, uint64_t *out_val) {
    int lo = 0;
    int hi = node->n - 1;
    while (lo <= hi) {
        int mid = (lo + hi) >> 1;
        int c = strcmp(key, node->keys[mid]);
        if (c == 0) {
            *out_val = node->vals[mid];
            return 1;
        }
        if (c < 0) {
            hi = mid - 1;
        } else {
            lo = mid + 1;
        }
    }
    if (node->leaf) {
        return 0;
    }
    return bt_lookup(node->ch[lo], key, out_val);
}

static void bt_inorder_hash(const BTreeNode *node, uint64_t *h) {
    for (int i = 0; i < node->n; i++) {
        if (!node->leaf) {
            bt_inorder_hash(node->ch[i], h);
        }
        *h ^= node->vals[i];
        *h *= 0x100000001B3ULL;
    }
    if (!node->leaf) {
        bt_inorder_hash(node->ch[node->n], h);
    }
}

static void bt_free(BTreeNode *node) {
    if (!node) {
        return;
    }
    for (int i = 0; i < node->n; i++) {
        if (!node->leaf) {
            bt_free(node->ch[i]);
        }
        free(node->keys[i]);
    }
    if (!node->leaf) {
        bt_free(node->ch[node->n]);
    }
    free(node);
}

uint32_t bench_btree_kv(void) {
    BTreeNode *root = bt_new_node(1);
    if (!root) {
        return 0;
    }
    char kbuf[32];
    const int N_KEYS = 2048;
    for (int i = 0; i < N_KEYS; i++) {
        int perm = (i * 733) % N_KEYS;
        snprintf(kbuf, sizeof(kbuf), "k_%05d_%02x", perm, perm & 0x3F);
        bt_insert(&root, kbuf, (uint64_t)(perm * 131 + 17));
    }

    uint64_t h = 0xCBF29CE484222325ULL;
    for (int i = 0; i < 8192; i++) {
        int perm = (i * 977) % N_KEYS;
        snprintf(kbuf, sizeof(kbuf), "k_%05d_%02x", perm, perm & 0x3F);
        uint64_t v = 0;
        if (bt_lookup(root, kbuf, &v)) {
            h ^= v + (uint64_t)i;
            h *= 0x100000001B3ULL;
        }
    }
    bt_inorder_hash(root, &h);
    bt_free(root);
    return (uint32_t)(h ^ (h >> 32));
}
