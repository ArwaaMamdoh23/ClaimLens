-- ClaimLens claim and evidence records. Run this in the Supabase SQL Editor.
create extension if not exists pgcrypto;

create table if not exists public.claims (
    id uuid primary key default gen_random_uuid(),
    user_id uuid not null default auth.uid() references auth.users(id) on delete cascade,
    incident_description text,
    insurance_type text not null,
    status text not null default 'processing'
        check (status in ('processing', 'awaiting_human_review', 'ready_for_review', 'awaiting_more_evidence', 'analysis_failed', 'reviewed')),
    created_at timestamptz not null default now(),
    updated_at timestamptz not null default now()
);

alter table public.claims add column if not exists incident_description text;

-- Keep existing databases compatible with the investigator report gate.
alter table public.claims drop constraint if exists claims_status_check;
alter table public.claims add constraint claims_status_check
    check (status in ('processing', 'awaiting_human_review', 'ready_for_review',
                      'awaiting_more_evidence', 'analysis_failed', 'reviewed'));

create table if not exists public.claim_evidence (
    id uuid primary key default gen_random_uuid(),
    claim_id uuid not null references public.claims(id) on delete cascade,
    user_id uuid not null default auth.uid() references auth.users(id) on delete cascade,
    original_filename text not null,
    content_type text not null,
    size_bytes bigint not null check (size_bytes >= 0),
    sha256 text not null,
    storage_path text not null unique,
    created_at timestamptz not null default now()
);

create table if not exists public.claim_analysis_runs (
    id uuid primary key default gen_random_uuid(),
    claim_id uuid not null references public.claims(id) on delete cascade,
    user_id uuid not null default auth.uid() references auth.users(id) on delete cascade,
    status text not null default 'completed' check (status in ('awaiting_review', 'completed', 'failed')),
    extracted_findings jsonb not null default '[]'::jsonb,
    validation_findings jsonb not null default '{}'::jsonb,
    damage_findings jsonb not null default '[]'::jsonb,
    report_text text,
    llm_provider text,
    llm_model text,
    created_at timestamptz not null default now()
);

alter table public.claim_analysis_runs drop constraint if exists claim_analysis_runs_status_check;
alter table public.claim_analysis_runs add constraint claim_analysis_runs_status_check
    check (status in ('awaiting_review', 'completed', 'failed'));

create table if not exists public.claim_review_actions (
    id uuid primary key default gen_random_uuid(),
    claim_id uuid not null references public.claims(id) on delete cascade,
    analysis_run_id uuid references public.claim_analysis_runs(id) on delete set null,
    user_id uuid not null default auth.uid() references auth.users(id) on delete cascade,
    action text not null check (action in ('confirmed', 'dismissed', 'amended', 'requested_more_evidence', 'no_more_evidence', 'completed')),
    finding_reference text,
    note text,
    amended_value jsonb,
    created_at timestamptz not null default now()
);

create table if not exists public.claim_audit_events (
    id uuid primary key default gen_random_uuid(),
    claim_id uuid references public.claims(id) on delete cascade,
    user_id uuid not null default auth.uid() references auth.users(id) on delete cascade,
    event_type text not null,
    details jsonb not null default '{}'::jsonb,
    created_at timestamptz not null default now()
);

create index if not exists claim_evidence_claim_id_idx on public.claim_evidence(claim_id);
create index if not exists claim_analysis_runs_claim_id_idx on public.claim_analysis_runs(claim_id);
create index if not exists claim_review_actions_claim_id_idx on public.claim_review_actions(claim_id);
create index if not exists claim_audit_events_claim_id_idx on public.claim_audit_events(claim_id);

create or replace function public.set_claim_updated_at()
returns trigger
language plpgsql
as $$
begin
    new.updated_at = now();
    return new;
end;
$$;

drop trigger if exists claims_set_updated_at on public.claims;
create trigger claims_set_updated_at before update on public.claims
    for each row execute function public.set_claim_updated_at();

grant select, insert, update, delete on public.claims to authenticated;
grant select, insert, update, delete on public.claim_evidence to authenticated;
grant select, insert, update, delete on public.claim_analysis_runs to authenticated;
grant select, insert on public.claim_review_actions to authenticated;
grant select, insert on public.claim_audit_events to authenticated;

alter table public.claims enable row level security;
alter table public.claim_evidence enable row level security;
alter table public.claim_analysis_runs enable row level security;
alter table public.claim_review_actions enable row level security;
alter table public.claim_audit_events enable row level security;

drop policy if exists claims_owner_all on public.claims;
create policy claims_owner_all on public.claims for all to authenticated
    using (auth.uid() = user_id) with check (auth.uid() = user_id);
drop policy if exists claim_evidence_owner_all on public.claim_evidence;
create policy claim_evidence_owner_all on public.claim_evidence for all to authenticated
    using (auth.uid() = user_id) with check (auth.uid() = user_id);
drop policy if exists claim_analysis_runs_owner_all on public.claim_analysis_runs;
create policy claim_analysis_runs_owner_all on public.claim_analysis_runs for all to authenticated
    using (auth.uid() = user_id) with check (auth.uid() = user_id);
drop policy if exists claim_review_actions_owner_select on public.claim_review_actions;
create policy claim_review_actions_owner_select on public.claim_review_actions for select to authenticated
    using (auth.uid() = user_id);
drop policy if exists claim_review_actions_owner_insert on public.claim_review_actions;
create policy claim_review_actions_owner_insert on public.claim_review_actions for insert to authenticated
    with check (auth.uid() = user_id);
drop policy if exists claim_audit_events_owner_select on public.claim_audit_events;
create policy claim_audit_events_owner_select on public.claim_audit_events for select to authenticated
    using (auth.uid() = user_id);
drop policy if exists claim_audit_events_owner_insert on public.claim_audit_events;
create policy claim_audit_events_owner_insert on public.claim_audit_events for insert to authenticated
    with check (auth.uid() = user_id);
