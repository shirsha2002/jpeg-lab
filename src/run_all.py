"""Rerun from the inputs, without overwriting the originally delivered results."""
import argparse
import study

if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--gpu",action="store_true")
    gpu = parser.parse_args().gpu
    study.OUT = study.ROOT / "reproduction" / "results"
    study.OUT.mkdir(exist_ok=True,parents=True)
    # Use a separate output directory for all consumers of study.OUT.
    import prepare, experiment, analysis, check, plots, demo
    demo.PAGE = study.OUT.parent / "Explore.html"
    prepare.prepare()
    check.codec_checks()
    experiment.run(2 if gpu else 6,False,gpu)
    data = analysis.load()
    analysis.summarize(*data)
    analysis.compare(data[1],data[2])
    check.replay()
    check.verify()
    plots.draw()
    demo.build()
    print("Complete. Open",demo.PAGE)
