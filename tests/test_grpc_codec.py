import pytest
import torch

from aes_fedlora.distributed.codec import decode_tensor, encode_tensor
from aes_fedlora.proto import federated_pb2


def test_tensor_codec_round_trips_lora_tensor() -> None:
    original = torch.tensor([[0.25, -1.5], [2.0, 3.75]], dtype=torch.float32)

    encoded = encode_tensor("layer.lora_A.weight", original)
    name, decoded = decode_tensor(encoded)

    assert name == "layer.lora_A.weight"
    torch.testing.assert_close(decoded, original)


def test_tensor_codec_rejects_mismatched_payload_shape() -> None:
    malformed = federated_pb2.Tensor(
        name="layer.lora_A.weight",
        dtype="float32",
        shape=[2, 2],
        data=b"\x00" * 4,
    )

    with pytest.raises(ValueError, match="payload size"):
        decode_tensor(malformed)
