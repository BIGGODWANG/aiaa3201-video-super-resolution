import pytest
from scripts.run_phone_evaluation import bounded_size


def test_phone_orientations_keep_aspect_and_even_network_dimensions():
    assert bounded_size(1280,720)==(320,180)
    assert bounded_size(720,1280)==(180,320)
    assert bounded_size(1080,1920)==(180,320)
    assert bounded_size(1000,1000)==(320,320)


def test_extreme_aspect_is_rejected_instead_of_silently_stretched():
    with pytest.raises(ValueError):bounded_size(100,2000)
