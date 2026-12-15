"""Small utilities."""


import numpy as np
import torch

from randomthought.util import (preprocess_images, compute_squared_l2_error, sorted_by_l2_error, batched,
                                clear_and_create_directory, create_directory, delete_directory_recursively)

def test_preprocess_images_layout_and_range():
    images = np.arange(2 * 28 * 28, dtype=np.uint8).reshape(2, 28, 28)
    out = preprocess_images(images)
    assert out.shape == (2, 1, 28, 28) and out.dtype == np.float32
    assert out.min() >= 0.0 and out.max() <= 1.0

def test_preprocess_images_discrete():
    images = np.array([[[0, 127], [128, 255]]], dtype=np.uint8)
    assert preprocess_images(images, digit_size=2, discrete=True).ravel().tolist() == [0.0, 0.0, 1.0, 1.0]

def test_sorted_by_l2_error():
    x = torch.zeros(3, 1, 2, 2)
    xhat = torch.stack([torch.full((1, 2, 2), v) for v in (2.0, 0.0, 1.0)])
    e2s, ks = sorted_by_l2_error(x, xhat)
    assert np.allclose(e2s, [16.0, 0.0, 4.0])
    assert ks.tolist() == [1, 2, 0]
    assert sorted_by_l2_error(x, xhat, reverse=True)[1].tolist() == [0, 2, 1]
    assert torch.equal(compute_squared_l2_error(x, xhat), torch.tensor([16.0, 0.0, 4.0]))

def test_batched_single_and_multiple_outputs():
    calls = []
    @batched(4)
    def op(x, y, *, offset):
        calls.append(len(x))
        return x + y + offset
    x, y = torch.arange(10.0), torch.ones(10)
    assert torch.equal(op(x, y, offset=1.0), x + 2.0)
    assert calls == [4, 4, 2]  # actually batched, the last batch taking the remainder

    @batched(3)
    def two(x):
        return x, 2 * x
    a, b = two(torch.arange(7.0))
    assert torch.equal(a, torch.arange(7.0)) and torch.equal(b, 2 * torch.arange(7.0))

def test_directories(tmp_path):
    target = tmp_path / "a" / "b"
    create_directory(str(target))  # str, and pathlib.Path below: both are accepted
    (target / "file.txt").write_text("x")
    clear_and_create_directory(target)
    assert target.is_dir() and not any(target.iterdir())
    delete_directory_recursively(tmp_path / "a")
    assert not (tmp_path / "a").exists()
    delete_directory_recursively(tmp_path / "does-not-exist")  # FileNotFoundError is ignored
