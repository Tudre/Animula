"""Register the looped Nanbeige target for this Edge-LLM v0.12.1 build only."""
from tensorrt_edgellm.builder import cli
from tensorrt_edgellm.builder.models import registry
from tensorrt_edgellm.builder.models.llama.modeling_llama import LlamaForCausalLM


class TwoPass:
    """Run the same physical decoder twice with disjoint logical KV inputs."""

    def __init__(self, decoder):
        self.decoder = decoder

    def __call__(self, hidden, past, rope, ragged, **kwargs):
        n = len(self.decoder.layers)
        if len(past) != 2 * n:
            raise ValueError("expected two sets of KV inputs")
        present, taps = [], []
        for offset in (0, n):
            # DecoderModel returns RMS-normalized output and pre-norm layer taps.
            hidden, cache, states = self.decoder(
                hidden, past[offset:offset+n], rope, ragged, **kwargs)
            present.extend(cache)
            taps.extend(states)
        return hidden, present, taps


class NanbeigeForCausalLM(LlamaForCausalLM):
    def __init__(self, ctx):
        if ctx.cfg.num_hidden_layers != 44 or ctx.cfg.num_attention_heads != 48:
            raise ValueError("expected converted Nanbeige4.3-3B, 44 logical layers")
        super().__init__(ctx)
        # Modules are lazy. Use only the first 22 checkpoint prefixes. The
        # external-weight backend interns bindings by name on both passes.
        self.model.layers = self.model.layers[:22]
        self.model = TwoPass(self.model)


class Definition:
    @staticmethod
    def load():
        return NanbeigeForCausalLM


def register():
    components = frozenset([registry.Component.LLM])
    family = registry.ModelFamily(
        "nanbeige", {"nanbeige": components}, {registry.Component.LLM: Definition()},
        configuration="llama.configuration", artifact_writer="llama.artifacts",
        weight_conversion="llama.weights")
    if "nanbeige" in registry.registered_root_types():
        raise RuntimeError("native Nanbeige support present, check the Edge-LLM revision")
    registry._BY_ROOT["nanbeige"] = family, components


if __name__ == "__main__":
    register()
    cli.main()
