"""Opt-in CoWISE trainer entry; importing the package never starts training."""


def main():
    from .plugin import install

    install()
    from verl.trainer.main_ppo import main as verl_main

    verl_main()


if __name__ == '__main__':
    main()
