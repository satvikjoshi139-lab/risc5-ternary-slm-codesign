#include <stdint.h>
#include "model_meta.h"
#include "weights_ternary_distilled.h"

struct LayerWeightsTernDist {
  const uint8_t *q;
  const uint8_t *k;
  const uint8_t *v;
  const uint8_t *o;
  const uint8_t *fc1;
  const uint8_t *fc2;
};

static const struct LayerWeightsTernDist g_tern_dist_layers[SLM_N_LAYERS] = {
  {
    tern_dist_blocks_0_attn_q_proj_weight,
    tern_dist_blocks_0_attn_k_proj_weight,
    tern_dist_blocks_0_attn_v_proj_weight,
    tern_dist_blocks_0_attn_o_proj_weight,
    tern_dist_blocks_0_mlp_fc1_weight,
    tern_dist_blocks_0_mlp_fc2_weight
  },
  {
    tern_dist_blocks_1_attn_q_proj_weight,
    tern_dist_blocks_1_attn_k_proj_weight,
    tern_dist_blocks_1_attn_v_proj_weight,
    tern_dist_blocks_1_attn_o_proj_weight,
    tern_dist_blocks_1_mlp_fc1_weight,
    tern_dist_blocks_1_mlp_fc2_weight
  },
  {
    tern_dist_blocks_2_attn_q_proj_weight,
    tern_dist_blocks_2_attn_k_proj_weight,
    tern_dist_blocks_2_attn_v_proj_weight,
    tern_dist_blocks_2_attn_o_proj_weight,
    tern_dist_blocks_2_mlp_fc1_weight,
    tern_dist_blocks_2_mlp_fc2_weight
  },
  {
    tern_dist_blocks_3_attn_q_proj_weight,
    tern_dist_blocks_3_attn_k_proj_weight,
    tern_dist_blocks_3_attn_v_proj_weight,
    tern_dist_blocks_3_attn_o_proj_weight,
    tern_dist_blocks_3_mlp_fc1_weight,
    tern_dist_blocks_3_mlp_fc2_weight
  }
};

const struct LayerWeightsTernDist *slm_get_tern_dist_layer(int layer) {
  return &g_tern_dist_layers[layer];
}

const int8_t *slm_get_tern_dist_tok_emb(void) {
  return tern_dist_tok_emb_weight;
}

const int8_t *slm_get_tern_dist_pos_emb(void) {
  return tern_dist_pos_emb_weight;
}

const int8_t *slm_get_tern_dist_lm_head(void) {
  return tern_dist_lm_head_weight;
}
