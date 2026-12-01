import hmac
import os
import time
import unittest
from unittest.mock import patch

import ai_model_policy as policy
import model_registry as registry
import routing_overrides as routing


class ModelPolicyTests(unittest.TestCase):
    def setUp(self):
        self.key = os.urandom(32).hex()
        self.enterContext(patch.dict(os.environ, {"CHAT_WONDER_API_KEY": self.key}))
        self.enterContext(patch.object(policy, "_expires", 0))
        self.enterContext(patch.object(policy, "_snapshot", {}))
        self.addCleanup(routing.bind_signed_tenant, None)

    def header(self, site, audience):
        claims = f"routing-v2:{site}:{audience}:{int(time.time())}"
        return claims + ":" + hmac.digest(self.key.encode(), claims.encode(), "sha256").hex()

    def test_only_authenticated_site_and_audience_can_use_approved_model(self):
        snapshot = {("PH", "lawyers"): policy.CATALOG, ("KR", "lawyers"): policy.CATALOG,
                    ("UK", "clients"): {policy.FALLBACK}}
        with patch.object(policy, "_fetch", return_value=snapshot):
            header = self.header("PH", "lawyers")
            routing.bind_signed_tenant(header)
            self.assertTrue(registry.model_permitted("legal", "deepseek-chat"))
            for invalid in [None, header.replace("lawyers", "clients"), self.header("PH", "clients"),
                            self.header("KR", "lawyers"), self.header("UK", "lawyers")]:
                routing.bind_signed_tenant(invalid)
                self.assertEqual(registry.resolve_model("legal", "deepseek-chat"), policy.FALLBACK)
                with self.assertRaises(registry.DeepSeekBlockedError):
                    registry.get_client("deepseek-chat", object(), persona="legal")
            routing.bind_signed_tenant(self.header("UK", "clients"))
            self.assertFalse(registry.model_permitted("intake", "gpt-5.6-terra"))
            self.assertFalse(registry.model_permitted("intake", "unknown"))

    def test_outage_after_expiry_discards_external_provider_approval(self):
        routing.bind_signed_tenant(self.header("UK", "clients"))
        with patch.object(policy, "_fetch", side_effect=[{("UK", "clients"): policy.CATALOG}, OSError()]):
            self.assertTrue(registry.model_permitted("intake", "deepseek-reasoner"))
            policy._expires = 0
            self.assertFalse(registry.model_permitted("intake", "deepseek-reasoner"))
            self.assertTrue(registry.model_permitted("intake", policy.FALLBACK))
