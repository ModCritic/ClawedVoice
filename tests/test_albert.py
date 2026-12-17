"""The ALBERT stand-in: its layer names match the weights Kokoro ships, and padding is masked.
Each check has a negative control. Whether it computes the same thing as the original is checked
against Kokoro's ONNX export in the quarantine run (a first run sealed off from the network; see
research/quarantine/), not here."""
import pytest

torch = pytest.importorskip("torch")
from clawed_voice import albert  # noqa: E402

# the names in the "bert" section of Kokoro v1.0's .pth weights, read from its pickle opcodes
# (2026-11-27)
SHIPPED = {"embeddings.word_embeddings.weight", "embeddings.position_embeddings.weight",
           "embeddings.token_type_embeddings.weight", "embeddings.LayerNorm.weight", "embeddings.LayerNorm.bias",
           "encoder.embedding_hidden_mapping_in.weight", "encoder.embedding_hidden_mapping_in.bias",
           "pooler.weight", "pooler.bias"} | {
    f"encoder.albert_layer_groups.0.albert_layers.0.{n}.{p}" for n in
    ("full_layer_layer_norm", "attention.query", "attention.key", "attention.value", "attention.dense",
     "attention.LayerNorm", "ffn", "ffn_output") for p in ("weight", "bias")}


def small():
    return albert.AlbertModel(albert.AlbertConfig(vocab_size=20, hidden_size=32, num_attention_heads=4,
                                                  intermediate_size=64, num_hidden_layers=3, max_position_embeddings=16))


def test_names_match_the_shipped_weights():
    assert set(small().state_dict()) == SHIPPED
    # negative control: a name off by one part would show up
    assert "encoder.albert_layer_groups.0.albert_layers.0.attention.output.dense.weight" not in SHIPPED


def test_padding_is_masked():
    torch.manual_seed(0)
    m = small().eval()
    ids = torch.tensor([[3, 5, 7, 0]])
    mask = torch.tensor([[1, 1, 1, 0]])
    a = m(ids, attention_mask=mask).last_hidden_state[0, :3]
    b = m(torch.tensor([[3, 5, 7, 9]]), attention_mask=mask).last_hidden_state[0, :3]
    assert torch.allclose(a, b, atol=1e-5)          # what sits under the mask doesn't matter
    # negative control: without the mask it does
    c = m(torch.tensor([[3, 5, 7, 9]])).last_hidden_state[0, :3]
    assert not torch.allclose(a, c, atol=1e-3)
