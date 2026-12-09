"""Next-action target consistent with the selector's legal-camera mask."""
import torch


def next_action_value(values, selected, keep_cams, done, mode='legal'):
    if mode == 'legacy':
        return values.max(dim=1).values * (1 - done)
    if mode != 'legal':
        raise ValueError('Target mode must be legal or legacy.')
    selected = selected.to(values.device).bool()
    keep = (torch.ones_like(selected) if keep_cams is None
            else keep_cams.to(values.device).bool().expand_as(selected))
    candidates = ~selected & keep
    exhausted = ~candidates.any(dim=1)
    # Match setup_args: after exhausting a restricted pool, repeats are allowed
    # within that pool. They must not open access to a forbidden camera.
    candidates = torch.where(exhausted[:, None], keep, candidates)
    terminal = done.bool()
    if ((~candidates.any(dim=1)) & ~terminal).any():
        raise ValueError('A nonterminal state has no legal camera.')
    best = values.masked_fill(~candidates, -torch.inf).max(dim=1).values
    return torch.where(terminal, torch.zeros_like(best), best)
