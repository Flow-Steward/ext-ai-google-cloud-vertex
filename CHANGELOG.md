# Changelog

## 0.1.16

- Update rpds-py to 2026.12.2 in both Linux runtime packages and repeat the existing package and test checks.

## 0.1.15

- Refresh the Pygments development dependency to 2.21.1.

## 0.1.14

- Update the bundled wheels and test lock for `google-auth` 2.63.7, `urllib3` 2.8.1.

## 0.1.13

- Update the bundled `google-auth` and `idna` wheels to 2.63.6 and 3.22.
- Update development and CI PyYAML to 6.0.5.

## 0.1.12

- Update the bundled wheels and CI dependency lock to `google-auth` 2.63.3, `cryptography` 51.0.1 and `idna` 3.21.
- Keep Regional Access Boundary lookup enabled for standard Google service-account keys that omit `universe_domain`.

## 0.1.11

- Update the bundled `cryptography` wheels and CI dependency lock to 51.0.0.

## 0.1.10

- Discover lists only the Gemini chat models your project can use in the configured location: speech, live audio, image, embedding and other non-chat models are left out, and each remaining model is checked with Google's free token count.
- Clear reasons when Google refuses: a project without billing or with a Free trial account shows as a billing problem, a model not served in the location as an unavailable model, and a request the model cannot handle as a capability mismatch.
- A step-by-step setup guide on the provider page: project, billing, API, service account, JSON key, fields, and what each message means.
- A new README.
- Update the hash-locked CI test dependency `packaging` to 26.4.
