"""Reconciles player identity between the Draft API and the Classic API.

The two APIs' bootstrap-static endpoints don't reliably share the same
element `id` for the same real player -- confirmed live (2026-08) that a
real, current batch of ~27 recently-transferred players had the two APIs
assign the same id range to different real people (e.g. id 580 was
Ronald Araujo, a DEF, in Draft's data, but a different real person, a MID
named Charles, in Classic's). `id` is each API's own sequential index
into its *current* elements list -- exactly what silently reassigns
whenever a new player is added, which is the actual root cause, not
staleness (both APIs' data was confirmed fresh at the time).

Any code resolving a Draft-API-sourced element id (from choices,
my-team, waivers, trades -- anywhere in fpl_assistant/draft/) to a real
player MUST treat Draft's own bootstrap-static as authoritative identity
for that id, never assume Classic's bootstrap-static agrees. Where
Classic-only data is also needed (e.g. price, which Draft's own
bootstrap-static doesn't carry at all), cross-reference by `code` -- a
stable Opta-linked identifier both APIs carry -- not by `id`.

Found and independently fixed twice in this codebase before being pulled
out here (draft/valuation.py's get_player_valuations, draft/state.py's
get_draft_state) -- centralizing the cross-reference logic means a
future draft-context tool needing a Classic-only field for a Draft-
sourced id doesn't have to rediscover this from scratch.
"""


def cross_reference_classic_field_by_code(
    draft_elements: list[dict], classic_elements: list[dict], field: str
) -> dict[int, object]:
    """{draft_element_id: classic_value_for_field}, joined by each
    player's `code`, not `id` -- see module docstring for why `id` isn't
    safe to use for this.

    A Draft element with no matching `code` on the Classic side (e.g. a
    brand new signing Classic hasn't listed yet) is simply absent from
    the result rather than raising -- callers that can't do anything
    useful without that field should treat a missing key as "skip this
    player", not guess a value.
    """
    classic_by_code = {e["code"]: e[field] for e in classic_elements}
    return {
        e["id"]: classic_by_code[e["code"]]
        for e in draft_elements
        if e["code"] in classic_by_code
    }
