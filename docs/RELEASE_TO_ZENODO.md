# GitHub and Zenodo release

Repository name: `hereditary-constitutive-certification`. Suggested unused tag: `v2.0.0`; metadata version: `2.0.0`. If the tag exists, choose a new tag and synchronize metadata. If you already have a repository, update that repository instead of creating a duplicate.

1. Extract the ZIP. Open the extracted repository directory in GitHub Desktop, or use Git below. Do not upload the outer ZIP as the only tracked file. Confirm public-release rights, whether to publish the draft manuscript, and the software license.
2. Sign in to https://zenodo.org/ and connect GitHub. Enable the repository in the Zenodo GitHub integration before publishing the GitHub release.
3. Publish a GitHub release tagged `v2.0.0` titled `CMAME reproducibility package v2.0.0`.
4. Open the archived release in Zenodo. Check the creator, title, license, files and assigned version-specific DOI. Add the actual DOI to the manuscript availability statement. Do not substitute either experimental dataset DOI. The version DOI identifies this exact archive; the concept DOI identifies the collection of versions.

For an empty remote repository:

```bash
git init
git add .
git commit -m "Archive final CMAME reproducibility package v2.0.0"
git branch -M main
git remote add origin YOUR_REPOSITORY_HTTPS_URL
git push -u origin main
```

For an existing repository, copy the files into your local clone, inspect `git status`, commit and push instead of initializing a new history. Use GitHub Desktop or Git CLI for the many files.

Official resources:
- https://help.zenodo.org/docs/vcs/enable-repository/
- https://help.zenodo.org/docs/vcs/archive-software/vcs-upload/
- https://help.zenodo.org/docs/vcs/describe-software/

Alternatively upload the ZIP as software via https://zenodo.org/uploads/new, after confirming release rights and metadata. Avoid creating duplicate records inadvertently.
