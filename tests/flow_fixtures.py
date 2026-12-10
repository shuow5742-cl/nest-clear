"""Shared configuration helpers for simulated picking flows."""

from dataclasses import replace

from nest_clear.config import Config


def legacy_picking_config(config: Config) -> Config:
    """Keep fixed scan positions for simulations that do not render the film frame."""
    vision = config.vision
    return replace(config, vision=replace(vision, film_window=replace(vision.film_window, enabled=False)))
