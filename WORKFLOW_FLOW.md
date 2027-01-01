# Connected workflow updates

The scheduled workflows still run at their own times. Completion events connect
the dependent work on the default branch.

1. **Weekend Phase 1 Rule Refresh** publishes historical rules. A successful
   run starts **Daily Full-Universe Top 10** for India and the US.
2. A successful **Daily Full-Universe Top 10** run starts
   **Daily Sentiment Feedback**. It grades only sessions that have closed and
   have an eligible pre-open capture. Its separate after-close schedule grades
   the latest eligible sessions later.
3. **Publish Connected Dashboard and Sheets** runs after the full scan,
   sentiment feedback, daily dashboard, forward validation, rule refresh or US report
   completes. It rebuilds from the latest committed default-branch data,
   publishes the dashboard and reports, syncs Sheets and deploys Pages.
   Failed upstream runs retain the last published data and are flagged in the
   publisher's run summary.

The publisher can also be run manually from Actions. Page deployment and
Sheets sync are separate jobs so a Pages configuration error does not block
Sheets. Runs are serialized and rebuild from the latest branch revision.
The Google Sheets test remains a manual utility.

## One-time GitHub configuration

- In **Settings → Pages → Build and deployment**, select **GitHub Actions**
  as the source to use the explicit Pages deployment. If Pages has not been
  enabled, configure-pages returns 404. Save the setting and rerun
  **Publish Connected Dashboard and Sheets**. The default Actions token cannot
  enable a new Pages site automatically.
- Allow Actions to write repository contents and deploy Pages. Branch
  protection must permit the automation's generated-data commits.
- Keep `GOOGLE_SHEETS_SPREADSHEET_ID` and
  `GOOGLE_SHEETS_SERVICE_ACCOUNT_JSON` configured as repository secrets,
  and share the spreadsheet with the service account as an editor.
- Merge the workflows into the default branch. GitHub only starts
  completion-triggered workflows when their files exist there.

GitHub Actions schedules and deployments can be delayed. A failed data
capture cannot be turned into a verified prediction by a downstream refresh.
