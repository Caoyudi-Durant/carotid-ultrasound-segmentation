# Publishing checklist

Before making the repository public:

- [x] Example images use neutral case identifiers.
- [x] The included images show no patient name or hospital identifier.
- [x] Common embedded metadata fields were checked and were empty.
- [x] Course PDFs, Word reports, archives, and generated QA files are excluded.
- [x] Third-party BUSAT source code and compiled binaries are excluded.
- [x] Common secret patterns were scanned in the source project.
- [ ] Confirm that you have permission to publish the six example images and manual annotations.
- [ ] Choose a license for your original code if you want others to reuse it.
- [ ] Review `git diff --cached` before the first commit.
- [ ] Replace the repository URL placeholder in the resume after publishing.
