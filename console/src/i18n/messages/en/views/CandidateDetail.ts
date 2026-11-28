/** The `CandidateDetail` view's messages (keys `views.candidate_detail.<name>`). English is the type of record. */
export const candidateDetail = {
  "views.candidate_detail.title": "Candidate",
  "views.candidate_detail.trail_models": "Models",
  "views.candidate_detail.not_a_digest": "(not a digest)",
  "views.candidate_detail.invalid": "The identifier in the address is not a sha256 digest, so nothing was requested.",
  "views.candidate_detail.trials_link": "Trials and their dev values: the Search screen",
  "views.candidate_detail.releases_title": "Release records that serve this candidate",
  "views.candidate_detail.releases_unreadable":
    'Unreadable: the release records could not be read, so nothing is said about them (this is not "none").',
  "views.candidate_detail.releases_none": "No release record names this candidate.",
  "views.candidate_detail.releases_caption": "Release records that serve this candidate, newest first",
  "views.candidate_detail.releases_more": "Only the newest 20 release records are listed, newest first.",
  "views.candidate_detail.permits_title": "Permits issued for this candidate",
  "views.candidate_detail.permits_unreadable":
    'Unreadable: the permits could not be read, so nothing is said about them (this is not "none").',
  "views.candidate_detail.permits_none": "No permit was issued for this candidate.",
  "views.candidate_detail.permits_caption": "Permits issued for this candidate, newest first",
  "views.candidate_detail.permits_more": "Only the newest 20 permits are listed, newest first.",
} as const;
