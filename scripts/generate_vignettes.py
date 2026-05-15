from argeval.vignettes import VignetteGenerator, GBM_CONDITION, GBM_PARAMETERS


def main():
    vignette_generator = VignetteGenerator(
        model_id="openai/gpt-oss-20b",
        max_tokens=16384,
        temperature=1.0,
        reasoning_effort="medium",
    )

    vignettes = vignette_generator.generate_vignettes(
        condition=GBM_CONDITION,
        parameter_space=GBM_PARAMETERS,
        verbose=True,
    )

    vignettes.save_to_json("../outputs/vignettes/gbm_vignettes.json")
    print()
    vignettes.print()


if __name__ == "__main__":
    main()
