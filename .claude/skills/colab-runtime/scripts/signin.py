#!/usr/bin/env python3
"""Sign the `colab` command-line tool in to Google from a machine with no browser.

    signin.py start     print the link the owner opens (nothing is left running)
    signin.py finish    read the one-time code on standard input, store the sign-in
    signin.py status    say whether a link is pending and whether the tool is signed in

Run it with the Python that has the tool installed (the one in `head -1 $(which colab)`).

The tool's own sign-in prints a link and then waits on its terminal for the
code. That needs one process to stay alive from the link to the code, and a
cloud session's machine can be restarted between two turns of a conversation:
the process dies, and the code the owner brings back belongs to nothing. This
file does the same sign-in in two short steps instead. What the waiting process
would have held in memory, the PKCE verifier, is kept in a file only this
machine can read until the code arrives, and is deleted then.

It uses the tool's own client, scopes and landing page, and stores the result
where the tool looks for it (its keyring entry), so afterwards `colab` behaves
exactly as if it had signed in itself. It needs a keyring that works without a
desktop: `pip install keyrings.alt` beside the tool.

STATE    where the pending verifier is kept (default: ~/.cache/colab-signin)
"""
import hashlib
import json
import os
import subprocess
import sys
import time
from base64 import urlsafe_b64encode
from importlib import resources

STATE = os.environ.get('STATE', os.path.expanduser('~/.cache/colab-signin'))
PENDING = os.path.join(STATE, 'pending.json')


def flow(verifier=None):
    """The tool's own sign-in request; with `verifier`, the one a link was made from."""
    from colab_cli import auth
    from google_auth_oauthlib.flow import InstalledAppFlow
    config = json.loads(resources.files('colab_cli').joinpath('oauth_config.json').read_text())
    f = InstalledAppFlow.from_client_config(config, auth.PUBLIC_SCOPES, code_verifier=verifier)
    f.redirect_uri = auth.REMOTE_REDIRECT_URI
    return f


def signed_in():
    """(True, last line) when the tool lists its machines without asking for anything."""
    tool = os.path.join(os.path.dirname(sys.executable), 'colab')
    r = subprocess.run([tool if os.path.exists(tool) else 'colab', 'sessions'], cwd='/tmp',
                       stdin=subprocess.DEVNULL, capture_output=True, text=True, timeout=120)
    lines = [ln for ln in (r.stdout + r.stderr).splitlines() if ln.strip()]
    asked = any('authorization code' in ln for ln in lines)
    return r.returncode == 0 and not asked, (lines[-1] if lines else '')


def start():
    os.makedirs(STATE, mode=0o700, exist_ok=True)
    f = flow()
    link, state = f.authorization_url(prompt='consent', token_usage='remote')
    challenge = urlsafe_b64encode(hashlib.sha256(f.code_verifier.encode()).digest()).decode().rstrip('=')
    if 'code_challenge=' + challenge not in link or 'code_challenge_method=S256' not in link:
        # Without the challenge the code alone could be redeemed by anyone who saw it.
        print('PKCE: NO - this link does not bind its code to this machine; do not ask for the code')
        return 1
    fd = os.open(PENDING, os.O_WRONLY | os.O_CREAT | os.O_TRUNC, 0o600)
    with os.fdopen(fd, 'w') as fh:
        json.dump({'verifier': f.code_verifier, 'state': state, 'made': time.time()}, fh)
    print('PKCE: yes (the code works once, and only with a file kept on this machine)')
    print('LINK: ' + link)
    return 0


def finish():
    if not os.path.exists(PENDING):
        print("no link is pending: run 'signin.py start' first")
        return 1
    code = ''.join(sys.stdin.readline().split())
    if not code:
        print('no code on standard input')
        return 1
    from colab_cli import auth
    pending = json.load(open(PENDING))
    f = flow(pending['verifier'])
    f.oauth2session.scope = None            # as the tool does: accept the scopes the owner granted
    try:
        token = f.fetch_token(code=code)
    except Exception as e:                  # the reason, never the code
        print('Google refused the code: %s' % str(e).replace(code, '<code>')[:300])
        print("a code works once and only with the link it came from; run 'signin.py start' for a new link")
        return 1
    f.oauth2session.scope = token.get('scope')
    auth._save_token_to_keyring(f.credentials.to_json())
    os.remove(PENDING)
    ok, last = signed_in()
    print(('SIGNED IN: ' if ok else 'the sign-in is stored, but the tool did not list its machines: ') + last)
    return 0 if ok else 1


def status():
    if os.path.exists(PENDING):
        age = time.time() - json.load(open(PENDING))['made']
        print('a link is pending, made %d min ago' % (age // 60))
    else:
        print('no link is pending')
    ok, last = signed_in()
    print(('signed in: ' if ok else 'not signed in: ') + last)
    return 0 if ok else 1


if __name__ == '__main__':
    steps = {'start': start, 'finish': finish, 'status': status}
    if len(sys.argv) != 2 or sys.argv[1] not in steps:
        print(__doc__.split('\n\n')[1])
        sys.exit(2)
    sys.exit(steps[sys.argv[1]]())
