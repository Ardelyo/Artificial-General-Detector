import pytest

from agd.core.domain import DOMAIN_PATTERN, validate_domain


def test_pattern_value():
    assert DOMAIN_PATTERN == r"^[A-Za-z0-9:_.-]{1,64}$"


@pytest.mark.parametrize("domain", ["text:en:general", "d", "a.b_c-d:1", "x" * 64])
def test_valid_domains_pass_through(domain):
    assert validate_domain(domain) == domain


@pytest.mark.parametrize(
    "domain", ["", "../etc/x", "a/b", "a b", "x" * 65, "text:en\n", "é", None, 3]
)
def test_invalid_domains_raise(domain):
    with pytest.raises(ValueError):
        validate_domain(domain)


def test_gateway_uses_the_core_pattern():
    import agd.core.domain as core_domain
    import agd.gateway.app as gateway_app

    assert gateway_app.DOMAIN_PATTERN is core_domain.DOMAIN_PATTERN
    assert not hasattr(gateway_app, "_DOMAIN_RE")
