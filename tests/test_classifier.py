import torch

from classifier import Classifier, accuracy, check, loss, predict
from configurations import SHAPE

B = 8


def random_batch() -> tuple[torch.Tensor, torch.Tensor]:
    torch.manual_seed(0)
    images = torch.rand(B, 3, 64, 64) * 2 - 1
    configs = torch.stack([torch.randint(n, (B,)) for n in SHAPE], dim=1)  # (B, 5)
    return images, configs


def test_shapes() -> None:
    images, configs = random_batch()
    model = Classifier()
    assert [logits.shape for logits in model(images)] == [(B, n) for n in SHAPE]
    assert loss(model, images, configs).shape == ()
    assert predict(model, images).shape == (B, len(SHAPE))
    assert accuracy(model, images, configs).shape == (len(SHAPE),)
    assert check(model, images, configs[0]).shape == (B,)


def test_loss_decreases() -> None:
    images, configs = random_batch()
    model = Classifier()
    optimizer = torch.optim.Adam(model.parameters(), lr=1e-3)
    first = loss(model, images, configs).item()
    for _ in range(30):
        value = loss(model, images, configs)
        optimizer.zero_grad()
        value.backward()
        optimizer.step()
    assert loss(model, images, configs).item() < first


def test_check_agrees_with_predict() -> None:
    images, _ = random_batch()
    model = Classifier()
    predicted = predict(model, images)
    assert check(model, images, predicted).all()  # (B, 5) config, one per image
    same = (predicted == predicted[0]).all(dim=1)
    assert torch.equal(check(model, images, predicted[0]), same)  # (5,) config, one sheet
    wrong = predicted.clone()
    wrong[:, 0] = (wrong[:, 0] + 1) % SHAPE[0]
    assert not check(model, images, wrong).any()
