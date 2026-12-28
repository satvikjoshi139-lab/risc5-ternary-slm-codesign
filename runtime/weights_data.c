#include "engines.h"
#include "vocab.h"
#include "weights_baseline.h"
#include "weights_ternary.h"

static const struct LayerWeightsBase g_base_layers[SLM_N_LAYERS] = {
  {
    base_blocks_0_attn_q_proj_weight,
    base_blocks_0_attn_k_proj_weight,
    base_blocks_0_attn_v_proj_weight,
    base_blocks_0_attn_o_proj_weight,
    base_blocks_0_mlp_fc1_weight,
    base_blocks_0_mlp_fc2_weight
  },
  {
    base_blocks_1_attn_q_proj_weight,
    base_blocks_1_attn_k_proj_weight,
    base_blocks_1_attn_v_proj_weight,
    base_blocks_1_attn_o_proj_weight,
    base_blocks_1_mlp_fc1_weight,
    base_blocks_1_mlp_fc2_weight
  },
  {
    base_blocks_2_attn_q_proj_weight,
    base_blocks_2_attn_k_proj_weight,
    base_blocks_2_attn_v_proj_weight,
    base_blocks_2_attn_o_proj_weight,
    base_blocks_2_mlp_fc1_weight,
    base_blocks_2_mlp_fc2_weight
  },
  {
    base_blocks_3_attn_q_proj_weight,
    base_blocks_3_attn_k_proj_weight,
    base_blocks_3_attn_v_proj_weight,
    base_blocks_3_attn_o_proj_weight,
    base_blocks_3_mlp_fc1_weight,
    base_blocks_3_mlp_fc2_weight
  }
};

static const struct LayerWeightsTern g_tern_layers[SLM_N_LAYERS] = {
  {
    tern_blocks_0_attn_q_proj_weight,
    tern_blocks_0_attn_k_proj_weight,
    tern_blocks_0_attn_v_proj_weight,
    tern_blocks_0_attn_o_proj_weight,
    tern_blocks_0_mlp_fc1_weight,
    tern_blocks_0_mlp_fc2_weight
  },
  {
    tern_blocks_1_attn_q_proj_weight,
    tern_blocks_1_attn_k_proj_weight,
    tern_blocks_1_attn_v_proj_weight,
    tern_blocks_1_attn_o_proj_weight,
    tern_blocks_1_mlp_fc1_weight,
    tern_blocks_1_mlp_fc2_weight
  },
  {
    tern_blocks_2_attn_q_proj_weight,
    tern_blocks_2_attn_k_proj_weight,
    tern_blocks_2_attn_v_proj_weight,
    tern_blocks_2_attn_o_proj_weight,
    tern_blocks_2_mlp_fc1_weight,
    tern_blocks_2_mlp_fc2_weight
  },
  {
    tern_blocks_3_attn_q_proj_weight,
    tern_blocks_3_attn_k_proj_weight,
    tern_blocks_3_attn_v_proj_weight,
    tern_blocks_3_attn_o_proj_weight,
    tern_blocks_3_mlp_fc1_weight,
    tern_blocks_3_mlp_fc2_weight
  }
};

const struct LayerWeightsBase *slm_get_base_layer(int layer) {
  return &g_base_layers[layer];
}

const struct LayerWeightsTern *slm_get_tern_layer(int layer) {
  return &g_tern_layers[layer];
}

const int8_t *slm_get_base_tok_emb(void) {
  return base_tok_emb_weight;
}

const int8_t *slm_get_tern_tok_emb(void) {
  return tern_tok_emb_weight;
}

uint64_t slm_get_baseline_model_bytes(void) {
  return (uint64_t)SLM_MODEL_BYTES_BASELINE;
}

uint64_t slm_get_ternary_model_bytes(void) {
  return (uint64_t)SLM_MODEL_BYTES_TERNARY;
}
