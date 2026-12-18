"""Shared configuration helpers for simulated picking flows."""

from dataclasses import replace

from nest_clear.config import Config, VisionConfig


def legacy_picking_config(config: Config) -> Config:
    """Keep fixed scan positions for simulations that do not render the film frame."""
    vision = config.vision
    return replace(config, vision=replace(vision, film_window=replace(vision.film_window, enabled=False)))


def without_small_hair_classifier(vision: VisionConfig) -> VisionConfig:
    """Exercise geometric and absorbance gates on synthetic candidates."""
    small = vision.small_hair_settings
    return replace(vision, small_hair=replace(small, objects=replace(small.objects, classifier_enabled=False)))
