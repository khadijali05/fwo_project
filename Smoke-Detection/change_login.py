"""Change only the administrator login; retain camera encryption settings."""
import getpass
from pathlib import Path
import sys
import winreg
from backend.authentication import AdministratorAuthenticator

ROOT = Path(__file__).resolve().parent

def main():
    print('Change Smoke Detection administrator login')
    print('Your password will not appear as you type. Press Ctrl+C to cancel.\n')
    username = input('New username: ').strip()
    if not username:
        print('Username cannot be empty. No changes saved.')
        return 1
    password = getpass.getpass('New password: ')
    confirmation = getpass.getpass('Confirm new password: ')
    if not password or password != confirmation:
        print('Passwords are empty or do not match. No changes saved.')
        return 1
    password_hash = AdministratorAuthenticator.hash_password(password)
    with winreg.CreateKey(winreg.HKEY_CURRENT_USER, 'Environment') as key:
        winreg.SetValueEx(key, 'SMOKE_DETECTION_ADMIN_USERNAME', 0, winreg.REG_SZ, username)
        winreg.SetValueEx(key, 'SMOKE_DETECTION_ADMIN_PASSWORD_HASH', 0, winreg.REG_SZ, password_hash)
    # Remove the obsolete generated login, without saving the new plaintext password.
    for path in [ROOT / 'data' / 'LOGIN.txt', Path(r'C:\Users\skhad\Documents\Codex\2026-10-28\https-github-com-khadijali05-acet-https\outputs\App Login.txt')]:
        try:
            path.unlink(missing_ok=True)
        except OSError:
            print('Could not remove old login file:', path)
    print('\nNew login saved. Camera encryption key preserved.')
    return 0

if __name__ == '__main__':
    try:
        raise SystemExit(main())
    except (KeyboardInterrupt, EOFError):
        print('\nCancelled.')
        raise SystemExit(1)
